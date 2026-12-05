"""Inference-only residual fitted with grouped official training folds."""
from collections import defaultdict
import numpy as np
from scipy.special import logit,expit
from pycocotools import mask
from .native360_boundary_rule import match_views,tube_iou

def groups(rows):
    by=defaultdict(list)
    for i,r in enumerate(rows):by[r['video_id']].append((i,r))
    return by

def log_odds(x):return logit(np.clip(x,1e-6,1-1e-6))

def compute(low,high):
    pairs=match_views(low,high)
    out=[]
    for i,row in enumerate(low):
        native=row['score']
        masks=row['segmentations']
        a=np.array([int(mask.area(r)) if r else 0 for r in masks],dtype=float)
        present=a>0
        crop=next((o['size'] for o in masks if o is not None),[1,1])
        x=[log_odds(native),present.mean(),np.log1p(a.mean()),np.log1p(a.mean()/np.prod(crop)*10000),
           np.std(a)/max(1.,a.mean()),np.count_nonzero(np.diff(present))/len(present)]
        rivals=[tube_iou(masks,r['segmentations'])*r['score'] for r in high if r['category_id']!=row['category_id']]
        x.append(max(rivals,default=0.))
        if i not in pairs:
            x.extend([0.]*13)
        else:
            j,agreement=pairs[i];other=high[j]
            b=np.array([int(mask.area(r)) if r else 0 for r in other['segmentations']],dtype=float)
            intersection=np.array([int(mask.area(mask.merge([r,s],intersect=True))) if r and s and a[t] and b[t] else 0
                for t,(r,s) in enumerate(zip(masks,other['segmentations']))],dtype=float)
            union=a+b-intersection
            active=union>0
            fi=intersection[active]/union[active] if active.any() else np.array([0.])
            conf=other['score']
            x.extend([1.,log_odds(conf),log_odds(conf)-log_odds(native),agreement,
                np.mean(fi),np.std(fi),np.quantile(fi,.15),(fi>=.75).mean(),
                intersection.sum()/max(1.,a.sum()),intersection.sum()/max(1.,b.sum()),
                np.mean((a>0)&(b==0)),np.mean((b>0)&(a==0)),np.log((1+b.mean())/(1+a.mean()))])
        assert len(x)==20 and np.isfinite(x).all()
        out.append(x)
    return out

def design(x,head):
    z=np.clip((x-np.asarray(head['mean']))/np.asarray(head['std']),-4.,4.)
    return np.column_stack([z,z[:,10:11]*z[:,[0,2,4,6,8,15]],z[:,7:8]*z[:,[0,3,6]]])

def predict(x,head,blend):
    return expit(x[:,0]+blend*2*np.tanh((design(x,head)@np.asarray(head['beta']))/2))

def adjust(low, auxiliary, geometry, fitted):
    assert all((a["video_id"],a["category_id"],a["score"])==(b["video_id"],b["category_id"],b["score"]) for a,b in zip(low,geometry))
    assert len(low)==len(geometry)
    if not low:return []
    by=groups(low);high=groups(auxiliary)
    x=np.zeros((len(low),20))
    for video,items in by.items():
        ids,tracks=zip(*items)
        x[list(ids)]=compute(tracks,[r for _,r in high[video]])
    blend=fitted["chosen"]["blend"]
    scores=predict(x,fitted["head"],blend) if blend else [r["score"] for r in low]
    return [dict(r,score=float(s)) for r,s in zip(geometry,scores)]
