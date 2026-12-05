# Copyright 2023 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================

from __future__ import absolute_import
from __future__ import print_function
from __future__ import division

import logging
from functools import partial

import torch
import torch.nn as nn
import torch.utils.checkpoint as cp
from timm.models.layers import DropPath
from torch.nn.init import normal_
import math
import torch.nn.functional as F
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
from einops import rearrange, repeat
import random
from mamba_ssm.ops.triton.layernorm_gated import RMSNorm as RMSNormGated, LayerNorm
from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
from mamba_ssm.ops.triton.ssd_combined import mamba_split_conv1d_scan_combined

try:
    from causal_conv1d import causal_conv1d_fn
except ImportError:
    causal_conv1d_fn = None
try:
    from Dwconv.dwconv_layer import DepthwiseFunction
except:
    DepthwiseFunction = None
# import selective_scan_cuda_oflex_rh

import warnings
import math
import numbers

import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.init import xavier_uniform_, constant_

try:
    from timm.models.layers import drop_path, to_2tuple, trunc_normal_
except:
    from timm.layers import drop_path, to_2tuple, trunc_normal_


class MVFuser(nn.Module):
    def __init__(
            self,
            d_model,
            d_state=8,
            d_conv=3,
            expand=1,
            dt_rank="auto",
            dt_min=0.001,
            dt_max=0.1,
            dt_init="random",
            dt_scale=1.0,
            dt_init_floor=1e-4,
            conv_bias=True,
            bias=False,
            use_fast_path=True,
            layer_idx=None,
            device=None,
            dtype=None,
            proj_drop=0.1,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank
        self.use_fast_path = use_fast_path
        self.layer_idx = layer_idx
        self.in_proj = nn.Linear(self.d_model, self.d_inner, bias=bias, **factory_kwargs)
        self.x_proj = nn.Linear(
            self.d_inner // 2, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs
        )
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner // 2, bias=True, **factory_kwargs)
        dt_init_std = self.dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(self.dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError
        dt = torch.exp(
            torch.rand(self.d_inner // 2, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)
        self.dt_proj.bias._no_reinit = True
        A = repeat(
            torch.arange(1, self.d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=self.d_inner // 2,
        ).contiguous()
        A_log = torch.log(A)
        self.A_log = nn.Parameter(A_log)
        self.A_log._no_weight_decay = True
        self.D = nn.Parameter(torch.ones(self.d_inner // 2, device=device))
        self.D._no_weight_decay = True
        self.out_proj = nn.Linear(self.d_inner // 2, self.d_model, bias=bias, **factory_kwargs)
        self.proj_drop = nn.Dropout(proj_drop)
        self.conv1d_x = nn.Conv1d(
            in_channels=self.d_inner // 2,
            out_channels=self.d_inner // 2,
            bias=conv_bias // 2,
            kernel_size=d_conv,
            groups=self.d_inner // 2,
            **factory_kwargs,
        )
        self.conv1d_z = nn.Conv1d(
            in_channels=self.d_inner // 2,
            out_channels=self.d_inner // 2,
            bias=conv_bias // 2,
            kernel_size=d_conv,
            groups=self.d_inner // 2,
            **factory_kwargs,
        )

        # Extra normalization layer right before output projection
        assert RMSNormGated is not None
        self.norm = RMSNormGated(self.d_inner // 2, eps=1e-5, norm_before_gate=True, **factory_kwargs)

        self.scale_init = 0.001
        self.scale = nn.Parameter(torch.tensor(self.scale_init))

        # Lightweight audio->video cross-attention for Delta modulation (Scheme B)
        self.use_ca_delta = True
        self.ca_ln_q = nn.LayerNorm(self.d_model)
        self.ca_ln_a = nn.LayerNorm(self.d_model)
        self.ca_q = nn.Linear(self.d_model, self.d_model, bias=False)
        self.ca_k = nn.Linear(self.d_model, self.d_model, bias=False)
        self.ca_v = nn.Linear(self.d_model, self.d_model, bias=False)
        self.ca_out = nn.Linear(self.d_model, self.d_model, bias=False)
        self.delta_alpha = nn.Parameter(torch.tensor(0.2))

        # Adaptive Dynamic Step Scheduling (ADSS)
        self.use_adaptive_delta = True  # can be toggled per instance
        self.delta_rank = self.dt_rank
        self.delta_max = 0.5
        self.ema_momentum = 0.9
        self.attn_tau = 1.5
        self.bias_hist_favor = 2.0

        # Bi-directional attention heads on pooled features (single-head, lightweight)
        self.ba_ln_v = nn.LayerNorm(self.d_model)
        self.ba_ln_a = nn.LayerNorm(self.d_model)
        self.ba_q_v = nn.Linear(self.d_model, self.d_model, bias=False)
        self.ba_k_a = nn.Linear(self.d_model, self.d_model, bias=False)
        self.ba_q_a = nn.Linear(self.d_model, self.d_model, bias=False)
        self.ba_k_v = nn.Linear(self.d_model, self.d_model, bias=False)

        # Tri-branch delta generators: D -> D//4 -> delta_rank
        def make_delta_mlp(D, R):
            return nn.Sequential(
                nn.LayerNorm(D),
                nn.Linear(D, max(1, D // 4)),
                nn.ReLU(inplace=True),
                nn.Linear(max(1, D // 4), R),
            )
        self.delta_v_mlp = make_delta_mlp(self.d_model, self.delta_rank)
        self.delta_a_mlp = make_delta_mlp(self.d_model, self.delta_rank)
        self.delta_h_mlp = make_delta_mlp(self.d_model, self.delta_rank)

        # Fusion network: [Vg, Ag, asym] -> 3 weights
        self.fuse_mlp = nn.Sequential(
            nn.Linear(self.d_model * 2 + 1, max(1, self.d_model // 4)),
            nn.ReLU(inplace=True),
            nn.Linear(max(1, self.d_model // 4), 3),
        )

        # EMA buffers for history-stable delta
        self.register_buffer('delta_ema', torch.zeros(1, self.delta_rank))
        self.register_buffer('ema_init', torch.tensor(0, dtype=torch.uint8))

    def forward(self, hidden_states, cond=None):
        """
        hidden_states: (B, L, D)
        Returns: same shape as hidden_states
        """
        _, seqlen, _ = hidden_states.shape
        # Lightweight audio->video cross-attention to modulate inputs (Scheme B)
        if (cond is not None) and self.use_ca_delta:
            if cond.dim() == 2:
                cond = cond.unsqueeze(1)  # (B, 1, C)
            # compute single-head cross-attention Q=x, K/V=audio tokens
            q = self.ca_q(self.ca_ln_q(hidden_states))            # (B, L, C)
            k = self.ca_k(self.ca_ln_a(cond))                     # (B, Na, C)
            v = self.ca_v(self.ca_ln_a(cond))                     # (B, Na, C)
            attn = torch.matmul(q, k.transpose(1, 2)) / math.sqrt(self.d_model)
            attn = F.softmax(attn, dim=-1)                        # (B, L, Na)
            a2v_ctx = torch.matmul(attn, v)                       # (B, L, C)
            a2v_ctx = self.ca_out(a2v_ctx)                        # (B, L, C)
            # FiLM-style modulation with small learnable strength
            hidden_states = hidden_states * (1.0 + torch.tanh(a2v_ctx) * self.delta_alpha)
        xz = self.in_proj(hidden_states)
        xz = rearrange(xz, "b l d -> b d l")
        x, z = xz.chunk(2, dim=1)
        A = -torch.exp(self.A_log.float())
        x = F.silu(F.conv1d(input=x, weight=self.conv1d_x.weight, bias=self.conv1d_x.bias, padding='same',
                            groups=self.d_inner // 2))
        z = F.silu(F.conv1d(input=z, weight=self.conv1d_z.weight, bias=self.conv1d_z.bias, padding='same',
                            groups=self.d_inner // 2))
        x_dbl = self.x_proj(rearrange(x, "b d l -> (b l) d"))  # [batch*num_patch, f_dim]
        dt_raw, B, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)

        # Inject Adaptive Dynamic Step Scheduling (ADSS) before dt_proj
        if self.use_adaptive_delta and (cond is not None):
            # Build global pooled features for current frame
            Bsz = hidden_states.size(0)
            Vg = hidden_states.mean(dim=1)  # (B, D)
            if cond.dim() == 3:
                Ag = cond.mean(dim=1)  # (B, D)
            elif cond.dim() == 2:
                Ag = cond  # (B, D)
            else:
                Ag = Vg.detach()  # fallback to video if audio malformed

            # Lightweight bi-directional attention scores (single-head)
            Vn = self.ba_ln_v(Vg)
            An = self.ba_ln_a(Ag)
            qv = self.ba_q_v(Vn); ka = self.ba_k_a(An)
            qa = self.ba_q_a(An); kv = self.ba_k_v(Vn)
            scale = math.sqrt(self.d_model) * self.attn_tau
            s_v2a = (qv * ka).sum(dim=-1, keepdim=True) / scale  # (B,1)
            s_a2v = (qa * kv).sum(dim=-1, keepdim=True) / scale  # (B,1)
            asym = (s_v2a - s_a2v).abs()                         # (B,1)

            # Tri-branch deltas in low-rank space
            dv = torch.tanh(self.delta_v_mlp(Vn))                # (B, R)
            da = torch.tanh(self.delta_a_mlp(An))                # (B, R)
            dh_base = torch.tanh(self.delta_h_mlp(Vn))           # (B, R)
            dema = self.delta_ema.expand(Bsz, -1)                # (B, R)
            dh = 0.5 * dh_base + 0.5 * dema

            # Adaptive fusion weights (favor history at init)
            fuse_in = torch.cat([Vn, An, asym], dim=-1)          # (B, 2D+1)
            logits = self.fuse_mlp(fuse_in)
            bias = logits.new_zeros(3); bias[2] = self.bias_hist_favor
            logits = logits + bias
            lambdas = F.softmax(logits, dim=-1)                  # (B,3)
            lv = lambdas[:, 0:1]; la = lambdas[:, 1:2]; lh = lambdas[:, 2:3]
            delta_adapt = (lv * dv + la * da + lh * dh).clamp(-self.delta_max, self.delta_max)  # (B, R)

            # Broadcast-add to dt_raw along sequence length
            dt_raw = dt_raw.view(Bsz, seqlen, self.dt_rank)
            dt_raw = dt_raw + delta_adapt.unsqueeze(1)
            dt_raw = dt_raw.view(Bsz * seqlen, self.dt_rank)
        else:
            dt_raw = dt_raw

        # Project dt to channel dimension and continue SSM
        dt = rearrange(self.dt_proj(dt_raw), "(b l) d -> b d l", l=seqlen)
        B = rearrange(B, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
        C = rearrange(C, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
        y = selective_scan_fn(x,
                              dt,
                              A,
                              B,
                              C,
                              self.D.float(),
                              z=None,
                              delta_bias=self.dt_proj.bias.float(),
                              delta_softplus=True,
                              return_last_state=None)

        y = rearrange(y, "b d l -> b l d")
        z = rearrange(z, "b d l -> b l d")
        y = self.norm(y, z)
        out = self.out_proj(y)
        out = self.proj_drop(out)

        # Update EMA buffer for history-stable delta during training
        if self.use_adaptive_delta and self.training:
            try:
                # Use last computed adaptive delta if available in scope
                # We recompute lightweight pooled features to avoid keeping large tensors
                Bsz = hidden_states.size(0)
                Vg = hidden_states.mean(dim=1)
                if cond is not None:
                    if cond.dim() == 3:
                        Ag = cond.mean(dim=1)
                    elif cond.dim() == 2:
                        Ag = cond
                    else:
                        Ag = Vg.detach()
                    Vn = self.ba_ln_v(Vg)
                    An = self.ba_ln_a(Ag)
                    dv = torch.tanh(self.delta_v_mlp(Vn))
                    da = torch.tanh(self.delta_a_mlp(An))
                    dh_base = torch.tanh(self.delta_h_mlp(Vn))
                    dema = self.delta_ema.expand(Bsz, -1)
                    dh = 0.5 * dh_base + 0.5 * dema
                    # simple average fusion for EMA update to reduce compute
                    delta_mean = (dv + da + dh) / 3.0
                    delta_mean = delta_mean.mean(dim=0, keepdim=True)  # (1, R)
                    m = self.ema_momentum
                    with torch.no_grad():
                        if self.ema_init.item() == 0:
                            self.delta_ema.copy_(delta_mean)
                            self.ema_init.fill_(1)
                        else:
                            self.delta_ema.mul_(m).add_((1 - m) * delta_mean)
            except Exception:
                # Do not break training due to EMA update
                pass

        return out * self.scale

class EnhancedChannelGate(nn.Module):
    """
    替代原始 CrossModalGate：分组通道调制 + 多摘要 + 可学习时序权重
    video_feat: (B, C, H, W); audio_feat: (B, C)
    """
    def __init__(self, in_channels, num_groups=8, reduction=4):
        super().__init__()
        # 当通道数不能整除分组数时，退化为单组，避免维度不整除
        if in_channels % num_groups != 0:
            num_groups = 1
        self.num_groups = num_groups
        self.group_channels = in_channels // num_groups

        mid_channels = in_channels // reduction
        self.mlp_global = nn.Sequential(
            nn.Linear(in_channels, mid_channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid_channels, num_groups * 2, bias=False),
        )
        self.mlp_first_half = nn.Sequential(
            nn.Linear(in_channels, mid_channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid_channels, num_groups * 2, bias=False),
        )
        self.mlp_second_half = nn.Sequential(
            nn.Linear(in_channels, mid_channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid_channels, num_groups * 2, bias=False),
        )

        self.temporal_weights = nn.Parameter(torch.ones(3) / 3.0)
        self.sigmoid = nn.Sigmoid()
        self._init_weights()

    def _init_weights(self):
        for mlp in [self.mlp_global, self.mlp_first_half, self.mlp_second_half]:
            nn.init.normal_(mlp[-1].weight, mean=0.0, std=0.01)

    def forward(self, video_feat, audio_feat):
        """
        video_feat: (B, C, H, W)
        audio_feat: (B, C)
        """
        B, C, H, W = video_feat.shape

        # 三种摘要
        half_dim = C // 2
        audio_global = audio_feat
        audio_first  = torch.cat([audio_feat[:, :half_dim], torch.zeros_like(audio_feat[:, half_dim:])], dim=1)
        audio_second = torch.cat([torch.zeros_like(audio_feat[:, :half_dim]), audio_feat[:, half_dim:]], dim=1)

        # 产生每组的 scale/bias
        gate_params_global = self.mlp_global(audio_global)  # (B, G*2)
        gate_params_first  = self.mlp_first_half(audio_first)
        gate_params_second = self.mlp_second_half(audio_second)

        weights = F.softmax(self.temporal_weights, dim=0)
        gate_params = (weights[0] * gate_params_global +
                       weights[1] * gate_params_first +
                       weights[2] * gate_params_second)              # (B, G*2)

        gate_scale, gate_bias = gate_params.chunk(2, dim=1)          # 各自 (B, G)
        gate_scale = self.sigmoid(gate_scale)

        # 【修复：避免对 view 的原地写入，改为向量化 out-of-place 计算】
        # 将每组的 scale/bias 展开到每个通道：(B, G) -> (B, C)
        scale_vec = torch.repeat_interleave(gate_scale, repeats=self.group_channels, dim=1)  # (B, G*cg) == (B, C)
        bias_vec  = torch.repeat_interleave(gate_bias,  repeats=self.group_channels, dim=1)  # (B, C)

        # 兜底裁剪（极少见；若 C 不是 G*cg，保证形状对齐）
        scale_vec = scale_vec[:, :C]
        bias_vec  = bias_vec[:, :C]

        # 扩展到 (B, C, 1, 1) 后做一次性仿射变换（out-of-place，不再做切片写回）
        scale_full = scale_vec.view(B, C, 1, 1)
        bias_full  = bias_vec.view(B, C, 1, 1)
        video_out  = video_feat * scale_full + bias_full

        return video_out



# =======================
#   关键帧/关键 token（保留定义，forward 暂不使用）
# =======================
class KeyFrameExtractor(nn.Module):
    """
    可微 Top-K 选择模块（原设计用于时间维；当前 forward 中暂不启用）
    """
    def __init__(self, d_model, num_keyframes=4, temperature=1.0):
        super().__init__()
        self.num_keyframes = num_keyframes
        self.temperature = temperature

        self.importance_net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 4),
            nn.ReLU(),
            nn.Linear(d_model // 4, 1),
        )
        self.motion_net = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, d_model // 4),
            nn.ReLU(),
            nn.Linear(d_model // 4, 1),
        )

    def forward(self, video_features, use_gumbel=True):
        B, T, D = video_features.shape
        importance_scores = self.importance_net(video_features).squeeze(-1)  # (B, T)

        motion_scores = torch.zeros_like(importance_scores)
        if T > 1:
            for t in range(T - 1):
                frame_pair = torch.cat([video_features[:, t], video_features[:, t + 1]], dim=-1)
                motion_score = self.motion_net(frame_pair).squeeze(-1)
                motion_scores[:, t] += motion_score
                motion_scores[:, t + 1] += motion_score

        uniform_positions = torch.linspace(0, T - 1, self.num_keyframes).long()
        uniform_bias = torch.zeros(B, T, device=video_features.device)
        for pos in uniform_positions:
            if pos < T:
                uniform_bias[:, pos] += 1.0

        total_scores = importance_scores + 0.3 * motion_scores + 0.1 * uniform_bias

        if use_gumbel and self.training:
            selection_weights = F.gumbel_softmax(total_scores, tau=self.temperature, hard=False)
            topk_weights, topk_indices = torch.topk(selection_weights, k=min(self.num_keyframes, T), dim=1)
            topk_weights = F.softmax(topk_weights, dim=1)
            batch_indices = torch.arange(B, device=video_features.device).unsqueeze(1).expand(-1, topk_weights.shape[1])
            selected_features = video_features[batch_indices, topk_indices]
            keyframe_features = selected_features * topk_weights.unsqueeze(-1)
            final_selection_weights = torch.zeros_like(selection_weights)
            final_selection_weights.scatter_(1, topk_indices, topk_weights)
        else:
            _, top_indices = torch.topk(total_scores, k=min(self.num_keyframes, T), dim=1)
            selection_weights = torch.zeros_like(total_scores)
            selection_weights.scatter_(1, top_indices, 1.0)
            batch_indices = torch.arange(B, device=video_features.device).unsqueeze(1).expand(-1, top_indices.shape[1])
            keyframe_features = video_features[batch_indices, top_indices]
            final_selection_weights = selection_weights

        if keyframe_features.shape[1] < self.num_keyframes:
            pad_size = self.num_keyframes - keyframe_features.shape[1]
            last_frame = keyframe_features[:, -1:, :].expand(-1, pad_size, -1)
            keyframe_features = torch.cat([keyframe_features, last_frame], dim=1)

        return keyframe_features, final_selection_weights


class VideoToAudioProjector(nn.Module):
    """
    将 video token 投影到 audio 维度（当前 forward 中暂不启用）
    """
    def __init__(self, video_dim, audio_dim, dropout=0.1):
        super().__init__()
        self.projection = nn.Sequential(
            nn.LayerNorm(video_dim),
            nn.Linear(video_dim, audio_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(audio_dim, audio_dim),
        )
        self.modality_embed = nn.Embedding(2, audio_dim)  # 0: V-ANCHOR, 1: A-NATIVE
        self.output_norm = nn.LayerNorm(audio_dim)
        self.residual_proj = nn.Linear(video_dim, audio_dim) if video_dim != audio_dim else nn.Identity()

    def forward(self, video_keyframes):
        B, K, _ = video_keyframes.shape
        projected = self.projection(video_keyframes) + self.residual_proj(video_keyframes)
        modality_ids = torch.zeros(B, K, dtype=torch.long, device=video_keyframes.device)
        projected = projected + self.modality_embed(modality_ids)
        projected = self.output_norm(projected)
        return projected


# =======================
#   四向 Mamba + MoE 门控
# =======================
class FourDirectionalMamba(nn.Module):
    """
    统一管理四向扫描（正/反/行/列）并用 MoE 门控融合。
    - 输入：fused_features/original_features: (B, L, D)
    - hw: 二维形状 (H, W)，用于行/列方向扫描（必须提供）
    """
    def __init__(self, d_model, d_state=16, num_directions=4):
        super().__init__()
        self.num_directions = num_directions
        self.direction_fusers = nn.ModuleList([
            MVFuser(d_model, d_state=d_state) for _ in range(num_directions)
        ])

        self.gate_network = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Linear(d_model, num_directions),
        )
        self.temperature = nn.Parameter(torch.tensor(1.0))
        self.adapter_proj1 = nn.Linear(d_model, d_model)
        self.adapter_proj2 = nn.Linear(d_model, d_model)

    def forward(self, fused_features, original_features, audio_global, video_global, hw=None):
        """
        fused_features:   (B, L, D)
        original_features:(B, L, D)
        audio_global:     (B, D)
        video_global:     (B, D)
        hw: (H, W) —— 行/列扫描所需的真实空间尺寸
        """
        B, L, D = fused_features.shape
        assert original_features.shape == fused_features.shape, \
            f"Shape mismatch: {original_features.shape} vs {fused_features.shape}"

        # 门控权重
        gate_input = torch.cat([audio_global, video_global], dim=-1)   # (B, 2D)
        gate_logits = self.gate_network(gate_input)                    # (B, 4)
        gate_weights = F.softmax(gate_logits / self.temperature, dim=-1)  # (B, 4)

        # 线性预处理
        proj_fused = self.adapter_proj1(fused_features)
        proj_orig  = self.adapter_proj1(original_features)

        directional_outputs = []

        # ---- Dir 0: 序列正向 ----
        m_in = torch.cat([proj_fused, proj_orig], dim=1)               # (B, 2L, D)
        m_out = self.direction_fusers[0](m_in)                         # (B, 2L, D)
        fused_out0, orig_out0 = m_out[:, :L, :], m_out[:, L:, :]
        directional_outputs.append((fused_out0, orig_out0))

        # ---- Dir 1: 序列反向 ----
        rf = torch.flip(proj_fused, [1])
        ro = torch.flip(proj_orig, [1])
        m_in = torch.cat([rf, ro], dim=1)
        m_out = self.direction_fusers[1](m_in)
        f1, o1 = m_out[:, :L, :], m_out[:, L:, :]
        fused_out1 = torch.flip(f1, [1])
        orig_out1  = torch.flip(o1, [1])
        directional_outputs.append((fused_out1, orig_out1))

        # 后续行/列方向需要 hw
        assert hw is not None and hw[0] * hw[1] == L, \
            f"FourDirectionalMamba requires valid hw, got {hw} while L={L}"
        H, W = hw

        # reshape 至 2D
        pf_2d = proj_fused.view(B, H, W, D)
        po_2d = proj_orig.view(B, H, W, D)

        # ---- Dir 2: 行方向（逐行）----
        rows_f = pf_2d.reshape(B * H, W, D)
        rows_o = po_2d.reshape(B * H, W, D)
        m_in = torch.cat([rows_f, rows_o], dim=1)                      # (B*H, 2W, D)
        m_out = self.direction_fusers[2](m_in)                          # (B*H, 2W, D)
        f2, o2 = m_out[:, :W, :], m_out[:, W:, :]
        f2 = f2.reshape(B, H, W, D).reshape(B, L, D)
        o2 = o2.reshape(B, H, W, D).reshape(B, L, D)
        directional_outputs.append((f2, o2))

        # ---- Dir 3: 列方向（逐列）----
        cols_f = pf_2d.permute(0, 2, 1, 3).reshape(B * W, H, D)        # (B*W, H, D)
        cols_o = po_2d.permute(0, 2, 1, 3).reshape(B * W, H, D)
        m_in = torch.cat([cols_f, cols_o], dim=1)                       # (B*W, 2H, D)
        m_out = self.direction_fusers[3](m_in)                          # (B*W, 2H, D)
        f3, o3 = m_out[:, :H, :], m_out[:, H:, :]
        f3 = f3.reshape(B, W, H, D).permute(0, 2, 1, 3).contiguous().reshape(B, L, D)
        o3 = o3.reshape(B, W, H, D).permute(0, 2, 1, 3).contiguous().reshape(B, L, D)
        directional_outputs.append((f3, o3))

        # ---- MoE 加权融合 ----
        final_fused = torch.zeros_like(fused_features)
        final_orig  = torch.zeros_like(original_features)
        for i, (f_out, o_out) in enumerate(directional_outputs):
            w = gate_weights[:, i].view(B, 1, 1)
            final_fused += w * f_out
            final_orig  += w * o_out

        # 残差
        final_fused = fused_features + self.adapter_proj2(final_fused)
        final_orig  = original_features + final_orig

        # 断言形状
        assert final_fused.shape == fused_features.shape
        assert final_orig.shape == original_features.shape

        return final_fused, final_orig, gate_weights

    @staticmethod
    def get_gate_entropy_loss(gate_weights):
        """
        计算门控的熵正则，鼓励非塌缩（可在外部以小权重加入总损失）
        gate_weights: (B, 4)
        """
        entropy = -torch.sum(gate_weights * torch.log(gate_weights + 1e-8), dim=1)  # (B,)
        target_entropy = math.log(gate_weights.shape[-1])
        return F.mse_loss(entropy, torch.full_like(entropy, target_entropy))


# =======================
#   轻量增强解码器块（保留）
# =======================
class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.k_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.v_proj = nn.Linear(dim, dim, bias=qkv_bias)

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, q, k, v):
        B, N, C = q.shape
        assert k.shape == v.shape
        B, M, C = k.shape

        q = self.q_proj(q).reshape(B, N, self.num_heads, C // self.num_heads)
        k = self.k_proj(k).reshape(B, M, self.num_heads, C // self.num_heads)
        v = self.v_proj(v).reshape(B, M, self.num_heads, C // self.num_heads)

        attn = torch.einsum('bnkc,bmkc->bknm', q, k) * self.scale
        attn = attn.softmax(dim=-1)
        x = torch.einsum('bknm,bmkc->bnkc', attn, v).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class MTEnhancer(nn.Module):
    """
    轻量自注意 + Mamba 跨模态增强
    【建议】后续可将 cross 分支替换为 FiLM/可变形 cross‑attn，增强空间选择性
    """
    def __init__(self, d_model, nhead, dropout=0.1):
        super().__init__()
        self.self_attn = Attention(d_model, nhead, proj_drop=dropout)
        self.cross_attn = MVFuser(d_model, d_state=16)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model)
        )

    def forward(self, x, visual):
        q = k = v = self.norm1(x)
        x = x + self.self_attn(q, k, v)

        # 【说明】此处 cross 仍沿用原设计：把 visual 序列夹在两侧，交给 Mamba 建模
        # 后续可替换为：FiLM/Deformable Cross-Attn 等具备空间选择性的模块
        x_m_x = self.cross_attn(torch.cat([self.norm2(x), visual, self.norm2(x)], dim=1))
        x = x + x_m_x[:, :x.shape[1], :] + x_m_x[:, -x.shape[1]:, :]

        x = x + self.dropout(self.mlp(self.norm3(x)))
        return x


# =======================
#   跨模态门控（原始版本）
# =======================
class CrossModalGate(nn.Module):
    """
    原始的跨模态门控模块：
    - 用audio特征通过MLP生成通道级门控权重
    - 将门控权重施加到video特征上

    Args:
        in_channels: 通道数
        reduction: MLP的通道缩减比例
        use_spatial: 是否使用空间门控（当前未使用）
    """

    def __init__(self, in_channels, reduction=4, use_spatial=False):
        super().__init__()
        self.use_spatial = use_spatial
        mid_channels = in_channels // reduction

        # 通道门控MLP
        self.mlp_channel = nn.Sequential(
            nn.Linear(in_channels, mid_channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid_channels, in_channels, bias=False),
            nn.Sigmoid()
        )

        # 空间门控（保留接口，但当前不使用）
        if self.use_spatial:
            self.conv_spatial = nn.Sequential(
                nn.Conv2d(in_channels, 1, kernel_size=3, padding=1, bias=False),
                nn.Sigmoid()
            )
        else:
            self.conv_spatial = None

    def forward(self, video_feat, audio_feat):
        """
        Args:
            video_feat: (B, C, H, W) - 视频特征
            audio_feat: (B, C) - 音频特征（全局）

        Returns:
            video_out: (B, C, H, W) - 门控后的视频特征
        """
        B, C, H, W = video_feat.shape

        # 1. 通道级门控
        gate_c = self.mlp_channel(audio_feat)  # (B, C)
        gate_c = gate_c.view(B, C, 1, 1)  # (B, C, 1, 1)
        video_out = video_feat * gate_c  # 广播相乘

        # 2. 空间门控（可选，当前不使用）
        if self.conv_spatial is not None:
            gate_s = self.conv_spatial(audio_feat)  # (B, 1, H, W)
            video_out = video_out * gate_s

        return video_out

class MFEModule(nn.Module):
    """
    Alternative implementation of MFE module with global pooling approach

    This version uses global statistics to generate enhancement weights,
    which may be more computationally efficient.
    """

    def __init__(self, feature_dim):
        super(MFEModule, self).__init__()
        self.feature_dim = feature_dim

        # Global average pooling
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)

        # Enhancement network
        self.enhancement_net = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 4),
            nn.ReLU(inplace=True),
            nn.Linear(feature_dim // 4, feature_dim),
            nn.Sigmoid()
        )

        self.mamba = MVFuser(feature_dim)

    def forward(self, visual_features, audio_features):
        """
        Alternative forward pass using global pooling

        Args:
            visual_features: Visual features, shape [B, T, D]
            audio_features: Audio features, shape [B, T, D]
            mixed_features: Mixed features, shape [B, T, D]

        Returns:
            enhanced_visual: Enhanced visual features, shape [B, T, D]
            enhanced_audio: Enhanced audio features, shape [B, T, D]
        """
        batch_size, time_steps, feature_dim = visual_features.shape
        fused_modal_features = visual_features + audio_features

        cross_modal_features = visual_features * audio_features

        cross_modal_features = self.mamba(cross_modal_features)
        # Global average pooling for each modality
        # [B, T, D] -> [B, D, T] -> [B, D, 1] -> [B, D]
        cross_modal_features = self.global_avg_pool(cross_modal_features.permute(0, 2, 1)).squeeze(-1)
        # audio_global = self.global_avg_pool(audio_features.transpose(1, 2)).squeeze(-1)

        # Cross-modal interaction through element-wise multiplication

        # Generate enhancement weights
        enhancement_weights = self.enhancement_net(cross_modal_features)  # [B, D]

        # Apply enhancement weights to all time steps
        # Expand weights: [B, D] -> [B, 1, D] -> [B, T, D]
        enhancement_weights = enhancement_weights.unsqueeze(1).expand(-1, time_steps, -1)

        # Channel-wise enhancement
        enhanced_feature = fused_modal_features * enhancement_weights

        enhanced_feature += visual_features

        return enhanced_feature