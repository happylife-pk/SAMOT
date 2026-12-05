"""Same-weight cross-resolution boundary rule; no ground truth or archived predictions."""
from collections import defaultdict
import numpy as np
from pycocotools import mask
from scipy.optimize import linear_sum_assignment
from .companion_fragments import postprocess_with_report

def tube_iou(left, right):
    assert len(left) == len(right)
    intersection, union = 0, 0
    for a, b in zip(left, right):
        area_a = int(mask.area(a)) if a else 0
        area_b = int(mask.area(b)) if b else 0
        overlap = int(mask.area(mask.merge([a, b], intersect=True))) if area_a and area_b else 0
        intersection += overlap
        union += area_a + area_b - overlap
    return intersection / union if union else 0.

def match_views(anchor, other):
    tables = []
    for rows in (anchor, other):
        table = defaultdict(list)
        for i,row in enumerate(rows):
            table[row['video_id'],row['category_id']].append(i)
        tables.append(table)
    matches = {}
    for key, group_a in tables[0].items():
        group_b = tables[1].get(key, [])
        if not group_b:
            continue
        overlap = np.array([[tube_iou(anchor[i]['segmentations'], other[j]['segmentations'])
                             for j in group_b] for i in group_a])
        # An unmatched row has zero benefit. Subtract the minimum support
        # first so a below-threshold edge cannot displace an eligible one.
        benefit = np.maximum(overlap - .20, 0.)
        u, v = linear_sum_assignment(-benefit)
        matches.update({group_a[i]:(group_b[j], float(overlap[i,j]))
                        for i,j in zip(u,v) if benefit[i,j] > 0})
    return matches

def iou(a,b):
    return float(mask.iou([a],[b],[0])[0,0])

def temporal_repair(hi,lo,boundaries):
    masks=list(hi)
    h=np.asarray(mask.area(hi),dtype=float)
    l=np.asarray(mask.area(lo),dtype=float)
    for t in range(1,len(hi)-1):
        if h[t]==0 and l[t]>0 and min(h[t-1],h[t+1])>0:
            if min(iou(lo[t],hi[t-1]),iou(lo[t],hi[t+1]))>=.45:
                masks[t]=lo[t]
        elif h[t]>0 and l[t]==0 and max(h[t-1],h[t+1])==0:
            masks[t]=lo[t]
        elif boundaries and min(h[t-1:t+2])>0 and l[t]>0:
            agreement=iou(hi[t],lo[t])
            if .4<=agreement<1 and min(iou(hi[t],hi[t-1]),iou(hi[t],hi[t+1]))>=.55:
                # Two independent temporal votes must support the secondary scale before a pixel changes.
                a,b,prev,nxt=mask.decode([hi[t],lo[t],hi[t-1],hi[t+1]]).transpose(2,0,1)
                fused=np.where((prev==nxt)&(b==prev),b,a).astype(np.uint8)
                item=mask.encode(np.asfortranarray(fused))
                item['counts']=item['counts'].decode('ascii')
                masks[t]=item
    return masks

def apply_rule(high,low):
    out=list(high)
    for i,(j,agreement) in match_views(high,low).items():
        if agreement>=.35:
            masks=temporal_repair(high[i]['segmentations'],low[j]['segmentations'],True)
            out[i]=dict(high[i],segmentations=masks)
    return postprocess_with_report(out)[0]
