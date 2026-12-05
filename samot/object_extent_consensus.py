"""Correct per-object sounding intervals when native scales agree and the scene remains active."""
from collections import Counter,defaultdict
from itertools import combinations
import numpy as np
from pycocotools import mask
from .native360_boundary_rule import match_views,postprocess_with_report
from .contour_rule import encoded


def area(r):
    return int(mask.area(r)) if r else 0


def repair(primary,geometry,views):
    mappings=[match_views(primary,v) for v in views]
    proposed=[dict(r,segmentations=list(r["segmentations"])) for r in geometry]
    by_video=defaultdict(list)
    for i,r in enumerate(geometry):by_video[r["video_id"]].append(i)
    info=Counter()
    zeros={}
    for vid,indices in by_video.items():
        original=np.array([[area(seg) for seg in geometry[i]["segmentations"]] for i in indices])
        active=(original>0).sum(0)
        for row_idx,i in enumerate(indices):
            if not all(i in m and m[i][1]>=.35 for m in mappings):continue
            others=[v[m[i][0]] for v,m in zip(views,mappings)]
            for t,scene in enumerate(active):
                if not scene:continue
                masks=[r["segmentations"][t] for r in others]
                present=[area(r)>0 for r in masks]
                if not original[row_idx,t] and all(present):
                    if min(float(mask.iou([a],[b],[0])[0,0]) for a,b in combinations(masks,2))<.55:continue
                    if len(views)==2:
                        z=masks[int(others[1]["score"]>others[0]["score"])]
                    else:
                        votes=mask.decode(masks).sum(axis=2)
                        z=encoded(votes>len(masks)/2)
                    if area(z):proposed[i]["segmentations"][t]=z
                elif original[row_idx,t] and scene>1 and not any(present):
                    shape=tuple(geometry[i]["segmentations"][t]["size"])
                    if shape not in zeros:zeros[shape]=encoded(np.zeros(shape,dtype=bool))
                    proposed[i]["segmentations"][t]=zeros[shape]
        after=np.array([[area(s) for s in proposed[i]["segmentations"]] for i in indices])
        for t in np.flatnonzero((active>0)&(~after.any(0))):
            # The native scene contains a source but every individual removal was proposed simultaneously.
            for i in indices:proposed[i]["segmentations"][t]=geometry[i]["segmentations"][t]
            after[:,t]=original[:,t]
        assert np.array_equal(active>0,after.any(0))
        info["added_track_frames"]+=int(((original==0)&(after>0)).sum())
        info["removed_track_frames"]+=int(((original>0)&(after==0)).sum())
    return postprocess_with_report(proposed)[0],dict(info)
