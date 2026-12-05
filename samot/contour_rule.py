"""Exact frozen prediction rule selected by full validation."""
import numpy as np
from scipy.ndimage import distance_transform_cdt
from pycocotools import mask
from .native360_boundary_rule import match_views,temporal_repair,iou

def signed(mask_region):
    """Clipped chessboard distance to the nearest opposite pixel in the image."""
    foreground = np.asarray(mask_region, dtype=bool)
    limit = 8
    if not foreground.any():
        return np.full(foreground.shape, -limit, dtype=np.int32)
    if foreground.all():
        return np.full(foreground.shape, limit, dtype=np.int32)
    inside = distance_transform_cdt(foreground, metric="chessboard")
    outside = distance_transform_cdt(~foreground, metric="chessboard")
    return np.minimum(inside, limit) - np.minimum(outside, limit)

def encoded(a):
    r=mask.encode(np.asfortranarray(a,dtype=np.uint8))
    r['counts']=r['counts'].decode('ascii')
    return r

def fill(raw,part,tight):
    new=raw.copy()
    new[tight]=part
    ratio=new.sum()/max(1,raw.sum())
    return encoded(new) if .80<=ratio<=1.25 and np.any(raw!=new) else None

def contours(anchor,base,view448,view512,recipes):
    pairs=match_views(anchor,view448)
    extra=match_views(anchor,view512)
    variants={k:[dict(row,segmentations=list(row['segmentations'])) for row in base] for k in recipes}
    changed={k:0 for k in variants}
    for i,(j,overlap) in pairs.items():
        if overlap<.35:continue
        more=view512[extra[i][0]]['segmentations'] if i in extra and extra[i][1]>=.35 else None
        for t,(p,a) in enumerate(zip(base[i]['segmentations'],view448[j]['segmentations'])):
            aa,bb=map(int,mask.area([p,a]))
            if not min(aa,bb) or not .55<=bb/aa<=1.8 or iou(p,a)<.40:continue
            b=more[t] if more is not None else None
            paired=b is not None and int(mask.area(b))>0 and iou(a,b)>=.55 and iou(p,b)>=.40
            stack=mask.decode([p,a,b] if paired else [p,a]).transpose(2,0,1).astype(bool)
            original,other=stack[:2]
            diffs=original!=other
            if not diffs.any():continue
            ys=np.flatnonzero(diffs.any(1));xs=np.flatnonzero(diffs.any(0))
            extent=(slice(max(0,ys[0]-9),min(original.shape[0],ys[-1]+10)),
                    slice(max(0,xs[0]-9),min(original.shape[1],xs[-1]+10)))
            prior=original[extent];hi=other[extent]
            d=signed(prior)
            if 'interpolated448' in variants:
                mixed=np.where(prior==hi,prior,(.60*d+.40*signed(hi))>=0)
                r=fill(original,mixed,extent)
                if r is not None:
                    variants['interpolated448'][i]['segmentations'][t]=r;changed['interpolated448']+=1
            if paired:
                third=stack[2][extent]
                for k in ('majority','majority_band3'):
                    if k not in variants:continue
                    support=(hi==third) if k=='majority' else (hi==third)&(np.abs(d)<=3)
                    r=fill(original,np.where(support,hi,prior),extent)
                    if r is not None:
                        variants[k][i]['segmentations'][t]=r;changed[k]+=1
    return variants,changed

def primary_raw(anchor,aux):
    base=list(anchor)
    for i,(j,v) in match_views(anchor,aux).items():
        if v>=.35:
            m=temporal_repair(anchor[i]['segmentations'],aux[j]['segmentations'],True)
            base[i]=dict(anchor[i],segmentations=m)
    return base
