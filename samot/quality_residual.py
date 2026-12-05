"""Isolated CPU prototype. No model patch, optimizer, training, or data loading.

Only the final exported confidence may change. Mask/class/topk/filter decisions
remain the parent's. Training targets use the EXISTING first native matcher.
"""
import torch
from torch import nn
from torch.nn import functional as F


class QualityResidual(nn.Module):
    def __init__(self, device=None):
        super().__init__()
        # No Linear constructor, random initialization, or extra mutable buffer.
        self.weight = nn.Parameter(torch.zeros(1, 257, device=device))
        self.bias = nn.Parameter(torch.zeros(1, device=device))

    def forward(self, embedding, quality):
        if embedding.shape[:-1] != quality.shape or embedding.shape[-1] != 256:
            raise ValueError('Require final video mask embedding (...,256) and aligned quality')
        x = torch.cat((F.layer_norm(embedding.detach().float(), (256,)),
                       quality.detach().float().unsqueeze(-1)), -1)
        return F.linear(x, self.weight, self.bias).squeeze(-1)


def quality_logits(quality, residual, eps=1e-6):
    if quality.shape != residual.shape or not 0 < eps < .5:
        raise ValueError('Misaligned quality/residual or invalid numerical epsilon')
    if not bool(torch.isfinite(quality).all()) or not bool(((quality>=0)&(quality<=1)).all()):
        raise ValueError('Native quality outside [0,1]')
    q = quality.detach().float().clamp(eps, 1-eps)
    return torch.log(q)-torch.log1p(-q)+residual


def adjust_selected_scores(original_score, class_probability, quality, residual):
    """Inputs ALREADY gathered by native confidence indices; no new selection.

Centered sigmoid difference preserves the original multiplication rounding at
zero. A duplicate query under different class hypotheses keeps its original p.
    """
    if original_score.ndim != 1 or any(x.shape != original_score.shape
            for x in (class_probability, quality, residual)):
        raise ValueError('Require aligned selected-track vectors')
    if original_score.dtype != torch.float32 or class_probability.dtype != torch.float32:
        raise ValueError('Audited native score path is float32')
    if not bool(((original_score>=0)&(original_score<=1)).all()):
        raise ValueError('Native score outside [0,1]')
    if not bool(((class_probability>=0)&(class_probability<=1)).all()):
        raise ValueError('Native class probability outside [0,1]')
    z = quality_logits(quality, torch.zeros_like(residual))
    difference = (z+residual).sigmoid()-z.sigmoid()
    result = (original_score+class_probability*difference).clamp(0,1)
    if not bool(torch.isfinite(result).all()):
        raise ValueError('Nonfinite adjusted score')
    return result


class FirstNativeMatch:
    """Return-None observer; consumes first native main matcher, not auxiliaries."""
    def __init__(self):
        self.first, self.calls, self.active = None, 0, False

    def begin(self):
        if self.active:
            raise RuntimeError('Previous matching was not consumed')
        self.first, self.calls, self.active = None, 0, True

    def hook(self, module, inputs, output):
        if self.active:
            if self.calls == 0:
                self.first = [(src.detach().clone(), tgt.detach().clone()) for src,tgt in output]
            self.calls += 1
        return None

    def consume(self, layers, batch):
        if not self.active or self.first is None or len(self.first) != layers*batch:
            raise RuntimeError('Native layer-major matching is missing/misaligned')
        result = self.first[(layers-1)*batch:layers*batch]
        self.first, self.active = None, False
        return result


def _check_sizes(logits, padded_hw, image_sizes):
    if logits.ndim != 5:
        raise ValueError('Require final native masks B,Q,T,Hp,Wp')
    b,q,t,_,_ = logits.shape
    ph,pw = padded_hw
    if not b or not t or len(image_sizes)!=b or ph<=0 or pw<=0:
        raise ValueError('Invalid batch/image sizes')
    for sizes in image_sizes:
        if len(sizes)!=t or any(not(0<h<=ph and 0<w<=pw) for h,w in sizes):
            raise ValueError('Frame crop sizes must align with padded images')
    return b,q,t


@torch.no_grad()
def native_mask_quality(logits, padded_hw, image_sizes, query_chunk=16):
    """Prediction-only quality at the augmented image extent, not GT pooling.

One frame and <=16 queries at a time avoids a second full-resolution BQTHW
tensor. Inference should reuse the parent's existing numerator/denominator.
    """
    b,q,t = _check_sizes(logits,padded_hw,image_sizes)
    if query_chunk<=0:
        raise ValueError('Positive query chunk required')
    numerator=logits.new_zeros((b,q),dtype=torch.float32)
    denominator=torch.zeros_like(numerator)
    for bi in range(b):
        for ti in range(t):
            h,w=image_sizes[bi][ti]
            for start in range(0,q,query_chunk):
                stop=min(q,start+query_chunk)
                mask=F.interpolate(logits[bi,start:stop,ti,None].float(),
                                   size=padded_hw,mode='bilinear',align_corners=False)[:,0,:h,:w]
                positive=mask>0
                numerator[bi,start:stop]+=(mask.sigmoid()*positive).sum((-1,-2))
                denominator[bi,start:stop]+=positive.sum((-1,-2))
    return numerator/(denominator+1e-6)


@torch.no_grad()
def matched_tube_iou(logits, clip_targets, matches, padded_hw, image_sizes, num_classes):
    """Training-only GT use; full T union includes GT-absent false foreground.

Invalid original dummy labels make a whole clip ineligible for the NEW loss;
the original matcher/targets/losses are untouched. Excluding only the bad slot
would incorrectly label unmatched queries in that clip as negatives.
    """
    b,q,t=_check_sizes(logits,padded_hw,image_sizes)
    if len(clip_targets)!=b or len(matches)!=b or num_classes<=0:
        raise ValueError('Target/matcher batch mismatch')
    target=logits.new_zeros((b,q),dtype=torch.float32)
    matched=torch.zeros((b,q),dtype=torch.bool,device=logits.device)
    valid_clip=torch.ones(b,dtype=torch.bool,device=logits.device)
    for bi,(annotation,pair) in enumerate(zip(clip_targets,matches)):
        src,slots=pair
        labels,masks,ids=(annotation[k] for k in ('labels','masks','ids'))
        n=labels.numel()
        if labels.ndim!=1 or masks.shape!=(n,t,*padded_hw) or ids.shape!=(n,t):
            raise ValueError('Native target labels/masks/IDs are misaligned')
        if src.ndim!=1 or src.shape!=slots.shape or src.dtype!=torch.int64 or slots.dtype!=torch.int64:
            raise ValueError('Expected native matcher int64 pairs')
        if src.numel() and (bool(((src<0)|(src>=q)).any()) or bool(((slots<0)|(slots>=n)).any())):
            raise ValueError('Matcher index outside native tensors')
        if src.unique().numel()!=src.numel() or slots.unique().numel()!=slots.numel():
            raise ValueError('Matcher must be one-to-one')
        matched[bi,src.to(logits.device)]=True
        if bool(((labels<0)|(labels>=num_classes)).any()):
            valid_clip[bi]=False
            continue
        for qi,ni in zip(src.tolist(),slots.tolist()):
            intersection=logits.new_zeros((),dtype=torch.float64)
            union=torch.zeros_like(intersection)
            for ti in range(t):
                h,w=image_sizes[bi][ti]
                prediction=F.interpolate(logits[bi,qi,ti][None,None].float(),
                    size=padded_hw,mode='bilinear',align_corners=False)[0,0,:h,:w]>0
                truth=masks[ni,ti,:h,:w].to(device=logits.device)>0
                if int(ids[ni,ti])<0 and bool(truth.any()):
                    raise ValueError('Invalid GT ID with positive native mask')
                intersection+=(prediction & truth).sum()
                union+=(prediction | truth).sum()
            target[bi,qi]=intersection/union.clamp_min(1)
    return target,matched,valid_clip


@torch.no_grad()
def original_high_confidence_queries(class_logits, quality, topk, confidence=.3):
    """Mirror native class-topk then original p*quality selection, without GT."""
    if class_logits.ndim!=3 or class_logits.shape[:2]!=quality.shape:
        raise ValueError('Require B,Q,K+1 logits with aligned quality')
    b,q,k1=class_logits.shape
    k=k1-1
    if not 0<topk<=q*k:
        raise ValueError('Invalid native class-topk count')
    p,flat=class_logits.softmax(-1)[...,:-1].flatten(1).topk(topk,dim=1,sorted=False)
    query=torch.div(flat,k,rounding_mode='floor')
    kept=p*quality.gather(1,query)>confidence
    result=torch.zeros((b,q),dtype=torch.bool,device=quality.device)
    for bi in range(b):
        result[bi,query[bi,kept[bi]]]=True
    return result


def supervised_quality_loss(head, embedding, quality, target, matched, valid_clip, hard_candidates):
    if any(x.shape!=quality.shape for x in (target,matched,hard_candidates)) or valid_clip.shape!=quality.shape[:1]:
        raise ValueError('Misaligned quality supervision')
    if any(x.dtype!=torch.bool for x in (matched,valid_clip,hard_candidates)):
        raise ValueError('Require boolean eligibility masks')
    eligible=valid_clip[:,None] & (matched | hard_candidates)
    residual=head(embedding,quality)
    terms=F.binary_cross_entropy_with_logits(quality_logits(quality,residual),target.detach(),reduction='none')
    count=eligible.sum()
    loss=(terms*eligible).sum()/count.clamp_min(1)
    return loss,dict(supervised_tracks=int(count),matched_tracks=int((eligible&matched).sum()),
        unmatched_hard_negative_tracks=int((eligible&~matched).sum()),
        skipped_invalid_label_clips=int((~valid_clip).sum()),
        target_iou_sum=float((target*eligible).sum()))
