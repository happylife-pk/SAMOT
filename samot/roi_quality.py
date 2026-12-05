"""Mask-aware, score-only quality module; no training or data loading on import."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .quality_residual import (FirstNativeMatch, adjust_selected_scores, quality_logits,
    native_mask_quality, matched_tube_iou, original_high_confidence_queries)

PREFIX='roi_quality_head.'
PARAMETER_NAMES=('input_weight','input_bias','output_weight','output_bias')


class ROIQualityHead(nn.Module):
    def __init__(self,seed=20261130,device=None):
        super().__init__()
        generator=torch.Generator(device='cpu');generator.manual_seed(seed)
        weight=torch.empty((64,769),device='cpu',dtype=torch.float32)
        weight.uniform_(-1/math.sqrt(769),1/math.sqrt(769),generator=generator)
        self.input_weight=nn.Parameter(weight.to(device=device))
        self.input_bias=nn.Parameter(torch.zeros(64,device=device))
        self.output_weight=nn.Parameter(torch.zeros((1,64),device=device))
        self.output_bias=nn.Parameter(torch.zeros(1,device=device))

    def forward(self,embedding,roi,quality):
        if embedding.shape!=roi.shape or embedding.shape[-1]!=256 or quality.shape!=embedding.shape[:-1]:
            raise ValueError('Require matching (...,256) query/ROI and (...) quality')
        e=F.layer_norm(embedding.detach().float(),(256,))
        r=F.layer_norm(roi.detach().float(),(256,))
        x=torch.cat((e,r,e*r,quality.detach().float().unsqueeze(-1)),-1)
        return F.linear(F.gelu(F.linear(x,self.input_weight,self.input_bias)),
                        self.output_weight,self.output_bias).squeeze(-1)


def valid_cell_fraction(image_hw,padded_hw,feature_hw,device):
    """Real resized ImageList extent, not original output resolution or GT mask."""
    h,w=map(int,image_hw);ph,pw=map(int,padded_hw);fh,fw=map(int,feature_hw)
    if not(0<h<=ph and 0<w<=pw and fh>0 and fw>0):
        raise ValueError('Image/padded/feature geometry mismatch')
    sy,sx=ph/fh,pw/fw
    y=((h-torch.arange(fh,device=device,dtype=torch.float32)*sy)/sy).clamp(0,1)
    x=((w-torch.arange(fw,device=device,dtype=torch.float32)*sx)/sx).clamp(0,1)
    return y[:,None]*x[None,:]


class ROIAccumulator:
    def __init__(self,num_queries,device,query_tile=16):
        if num_queries<0 or query_tile<=0:raise ValueError('Invalid pooling dimensions')
        self.num_queries,self.query_tile=int(num_queries),int(query_tile)
        self.numerator=torch.zeros((num_queries,256),dtype=torch.float64,device=device)
        self.mass=torch.zeros(num_queries,dtype=torch.float64,device=device)
        self.frames=0;self.finished=False;self.grid=None

    @torch.no_grad()
    def update(self,features,logits,image_sizes,padded_hw,frame_start):
        if self.finished or frame_start!=self.frames:
            raise ValueError('Pooling reused or frames skipped/reordered')
        if features.ndim!=4 or logits.ndim!=4 or features.shape[1]!=256:
            raise ValueError('Require T,256,H,W and Q,T,H,W')
        t,_,h,w=features.shape
        if logits.shape!=(self.num_queries,t,h,w) or len(image_sizes)!=t or t==0:
            raise ValueError('ROI mask/feature/frame alignment mismatch')
        if features.device!=self.numerator.device or logits.device!=features.device:
            raise ValueError('ROI inputs must already be on the native mask device')
        geometry=(h,w,*map(int,padded_hw))
        if self.grid is not None and self.grid!=geometry:
            raise ValueError('Native grid/padding changed inside one video')
        self.grid=geometry
        if not bool(torch.isfinite(features).all()) or not bool(torch.isfinite(logits).all()):
            raise ValueError('Nonfinite native pooling inputs')
        # Fixed per-frame/tile arithmetic makes accumulation independent of
        # caller chunk partition. No operation writes into old detached tensors.
        for ti in range(t):
            valid=valid_cell_fraction(image_sizes[ti],padded_hw,(h,w),features.device)
            feature=features[ti].detach().float()
            for start in range(0,self.num_queries,self.query_tile):
                end=min(start+self.query_tile,self.num_queries)
                mask=logits[start:end,ti].detach().float()
                weights=mask.sigmoid()*(mask>0)*valid
                num=torch.einsum('qhw,chw->qc',weights,feature)
                mass=weights.sum((-1,-2))
                self.numerator[start:end].add_(num.double())
                self.mass[start:end].add_(mass.double())
            self.frames+=1

    @torch.no_grad()
    def finish(self,expected_frames):
        if self.finished or self.frames!=expected_frames or expected_frames<=0:
            raise ValueError('Incomplete/reused video ROI')
        self.finished=True
        roi=torch.where(self.mass[:,None]>0,self.numerator/self.mass[:,None].clamp_min(1e-12),
                        torch.zeros_like(self.numerator)).float()
        if not bool(torch.isfinite(roi).all()):raise ValueError('Nonfinite ROI')
        return roi


def begin_matches(model):model._roi_quality_capture.begin()


def append_training_loss(model,losses,outputs,mask_features,clip_targets,batched_inputs,images):
    embed,masks,classes=(outputs[k] for k in ('pred_mask_embed','pred_masks','pred_logits'))
    layers,batch,queries,channels=embed.shape
    if channels!=256 or masks.ndim!=6 or mask_features.shape[:2]!=(batch,masks.shape[3]):
        raise ValueError('Unexpected native video output dimensions')
    frames=masks.shape[3];padded_hw=tuple(images.tensor.shape[-2:])
    if len(images.image_sizes)!=batch*frames:raise ValueError('ImageList order mismatch')
    sizes=[list(images.image_sizes[b*frames:(b+1)*frames]) for b in range(batch)]
    for b in range(batch):
        if sizes[b]!=[tuple(i.image_size) for i in batched_inputs[b]['instances']]:
            raise ValueError('Augmented Instances/ImageList extent mismatch')
    matches=model._roi_quality_capture.consume(layers,batch)
    rois=[]
    for b in range(batch):
        accumulator=ROIAccumulator(queries,mask_features.device)
        for start in range(0,frames,5):
            end=min(start+5,frames)
            accumulator.update(mask_features[b,start:end],masks[-1,b,:,start:end],
                               sizes[b][start:end],padded_hw,start)
        rois.append(accumulator.finish(frames))
    roi=torch.stack(rois)
    quality=native_mask_quality(masks[-1],padded_hw,sizes)
    target,matched,valid=matched_tube_iou(masks[-1],clip_targets,matches,padded_hw,sizes,
                                       model.sem_seg_head.num_classes)
    hard=original_high_confidence_queries(classes[-1],quality,model.test_topk_per_image)
    eligible=valid[:,None]&(matched|hard)
    residual=model.roi_quality_head(embed[-1],roi,quality)
    terms=F.binary_cross_entropy_with_logits(quality_logits(quality,residual),target,reduction='none')
    loss=(terms*eligible).sum()/eligible.sum().clamp_min(1)
    if 'loss_roi_quality' in losses:raise ValueError('Quality loss already exists')
    model._roi_quality_last_loss_diagnostics=dict(supervised_tracks=int(eligible.sum()),
        matched_tracks=int((eligible&matched).sum()),unmatched_hard_negative_tracks=int((eligible&~matched).sum()),
        skipped_invalid_label_clips=int((~valid).sum()),native_matcher_calls=model._roi_quality_capture.calls,
        roi_shape=list(roi.shape),quality_mean=float(quality.mean()),target_iou_sum=float((target*eligible).sum()))
    return dict(losses,loss_roi_quality=loss)


def consume_inference(accumulator,features,logits,sizes,pads,start):
    count=features.shape[0]
    selected_pads=pads[start:start+count]
    if len(selected_pads)!=count or any(tuple(x)!=tuple(selected_pads[0]) for x in selected_pads):
        raise ValueError('Native feature chunks use incompatible padding')
    accumulator.update(features,logits,sizes[start:start+count],selected_pads[0],start)


def finish_inference(model,accumulator,embedding,class_prob,quality,indices,scores,num_frames,query_ids):
    roi=accumulator.finish(num_frames)
    if roi.shape!=(embedding.shape[0],256):raise ValueError('Native selected-query alignment mismatch')
    residual=model.roi_quality_head(embedding[indices],roi[indices],quality[indices])
    result=adjust_selected_scores(scores,class_prob[indices],quality[indices],residual)
    model._roi_quality_last_inference=dict(frames=num_frames,topk_rows=len(embedding),selected_rows=len(indices),
        empty_roi_rows=int((accumulator.mass==0).sum()),residual_abs_max=float(residual.abs().max()) if len(indices) else 0.,
        score_abs_change_max=float((result-scores).abs().max()) if len(indices) else 0.,
        topk_duplicate_query_rows=int(len(query_ids)-query_ids.unique().numel()),
        selected_duplicate_query_rows=int(len(indices)-query_ids[indices].unique().numel()),
        topk_query_ids=query_ids.detach().cpu().tolist(),confidence_indices=indices.detach().cpu().tolist())
    return result


def freeze_parent_parameters(model):
    expected=[PREFIX+n for n in PARAMETER_NAMES]
    found=[]
    for name,p in model.named_parameters():
        p.requires_grad_(name in expected);p.grad=None
        if p.requires_grad:found.append(name)
    if found!=expected:raise ValueError('Unexpected trainable quality tensors')
    return found
