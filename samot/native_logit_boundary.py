"""Read the native decoder's pre-threshold mask evidence without modifying its outputs."""
import numpy as np
import torch
from torch.nn import functional as F
from pycocotools import mask
from .contour_rule import signed, encoded
from .native360_boundary_rule import match_views, postprocess_with_report


class MaskEvidence:
    def __init__(self, model):
        namespace = vars(model)
        consume = namespace["_roi_consume"]
        finish = namespace["_roi_finish"]
        self.parts = []
        self.selected = None

        def keep(acc, features, logits, sizes, pads, start):
            result = consume(acc, features, logits, sizes, pads, start)
            assert all(tuple(hw) == tuple(sizes[0]) for hw in sizes)
            assert all(tuple(hw) == tuple(pads[0]) for hw in pads)
            assert start == sum(z.shape[1] for z, _, _ in self.parts)
            self.parts.append((logits.detach().cpu(), tuple(sizes[0]), tuple(pads[0])))
            return result

        def final(module, acc, emb, probs, quality, idx, scores, frames, query_ids):
            result = finish(module, acc, emb, probs, quality, idx, scores, frames, query_ids)
            assert self.selected is None
            self.selected = idx.detach().cpu()
            return result

        self.consume = keep
        self.finish = final

    def collect(self, output, device):
        native = output["pred_masks"]
        n, length, height, width = native.shape
        idx = self.selected
        assert idx is not None and len(idx) == n
        self.selected = None
        bands = [[] for _ in range(n)]
        start = 0
        for all_logits, (y,x), pad in self.parts:
            span = all_logits.shape[1]
            if n:
                coarse = all_logits.index_select(0, idx).to(device)
                scaled = F.interpolate(coarse, size=pad, mode="bilinear", align_corners=False)[:, :, :y, :x]
                z = F.interpolate(scaled, size=(height, width), mode="bilinear", align_corners=False)
                assert torch.equal((z > 0).cpu(), native[:, start:start+span].cpu()), "native sign reconstruction"
                for i in range(n):
                    inner = (z[i]>=1.5).cpu().numpy()
                    outer = (z[i]>-1.5).cpu().numpy()
                    bands[i].extend((encoded(a),encoded(b)) for a,b in zip(inner,outer))
            start += span
        assert start == length
        self.parts.clear()
        return bands


def apply_evidence(primary, geometry, mid, high, bands):
    left, right = match_views(primary, mid), match_views(primary, high)
    result = {key: list(geometry) for key in ("strong512", "corroborated_fringe")}
    edits = dict.fromkeys(result, 0)
    for i, (j, agreement) in right.items():
        if agreement < .35:
            continue
        base = geometry[i]
        assert all(base[k] == primary[i][k] for k in ("video_id","category_id","score"))
        m = mid[left[i][0]]["segmentations"] if i in left and left[i][1] >= .35 else None
        revised = {key: list(base["segmentations"]) for key in result}
        for t, original in enumerate(base["segmentations"]):
            h = high[j]["segmentations"][t]
            if not original or not h or not mask.area(original) or not mask.area(h):
                continue
            if mask.iou([original],[h],[0])[0,0] < .40:
                continue
            raw, inner, outer = mask.decode([original,*bands[j][t]]).transpose(2,0,1).astype(bool)
            flip = (inner & ~raw) | (~outer & raw)
            if not flip.any():
                continue
            yy, xx = np.nonzero(flip)
            region = (slice(max(0,yy.min()-8),min(raw.shape[0],yy.max()+9)),
                      slice(max(0,xx.min()-8),min(raw.shape[1],xx.max()+9)))
            current=raw[region]
            depth=np.abs(signed(current))
            choices={"strong512":flip[region] & (depth<=3)}
            if m is not None and m[t] and mask.area(m[t]) and mask.iou([m[t]],[h],[0])[0,0]>=.55:
                partner=mask.decode(m[t]).astype(bool)[region]
                choices["corroborated_fringe"]=flip[region] & (partner!=current) & (depth<=6)
            for key, accepted in choices.items():
                if not accepted.any():
                    continue
                change=raw.copy()
                change[region] ^= accepted
                if .80<=change.sum()/raw.sum()<=1.25:
                    revised[key][t]=encoded(change)
                    edits[key]+=1
        for key in result:
            result[key][i]=dict(base,segmentations=revised[key])
    return {k:postprocess_with_report(v)[0] for k,v in result.items()}, edits
