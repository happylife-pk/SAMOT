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
from .query_scan import SemanticScanner

try:
    from timm.models.layers import drop_path, to_2tuple, trunc_normal_
except:
    from timm.layers import drop_path, to_2tuple, trunc_normal_

class DetailedOrderPredictor(nn.Module):
    """
    带详细注释和可视化的Order Predictor实现
    """

    def __init__(self, feature_dim=256, hidden_dim=128):
        super(DetailedOrderPredictor, self).__init__()

        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim

        # 下采样模块
        self.downsample = nn.Sequential(
            nn.AdaptiveAvgPool1d(feature_dim // 2),  # 下采样到1/4
            nn.LayerNorm(feature_dim // 2)
        )

        # MLP模块
        self.mlp = nn.Sequential(
            nn.Linear(feature_dim // 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1)
        )

        # 输出层 - 预测每层的重要性
        self.importance_predictor = nn.Sequential(nn.Linear(hidden_dim // 2, hidden_dim // 4),
                                                  nn.Linear(hidden_dim // 4, 1))

    def forward(self, fall_features, return_intermediate=False):
        """
        Args:
            fall_features: [B, total_tokens, C]
            return_intermediate: 是否返回中间结果用于可视化
        """
        B, total_tokens, C = fall_features.shape

        # === 步骤1: 下采样 ===
        # features_for_pool = fall_features.permute(0, 2, 1)
        downsampled = self.downsample(fall_features)  # [B, C//4, total_tokens]


        # === 步骤2: MLP处理 ===
        processed_global = self.mlp(downsampled)  # [B, hidden_dim//2]

        # === 步骤3: 预测每层重要性分数 ===
        importance_scores = self.importance_predictor(processed_global).squeeze(-1)  # [B, num_layers]

        # === 步骤4: 生成扫描索引 ===
        # 使用重要性分数排序生成动态扫描顺序
        scan_indices = torch.argsort(importance_scores, dim=1, descending=True)

        return scan_indices

class Dynamic_Mamba(nn.Module):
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
        self.x_proj_f = nn.Linear(
            self.d_inner // 2, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs
        )
        self.x_proj_d = nn.Linear(
            self.d_inner // 2, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs
        )
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner // 2, bias=True, **factory_kwargs)
        self.dt_proj_f = nn.Linear(self.dt_rank, self.d_inner // 2, bias=True, **factory_kwargs)
        self.dt_proj_d = nn.Linear(self.dt_rank, self.d_inner // 2, bias=True, **factory_kwargs)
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
        self.A_log_f = nn.Parameter(A_log)
        self.A_log_f._no_weight_decay = True
        self.A_log_d = nn.Parameter(A_log)
        self.A_log_d._no_weight_decay = True

        self.D = nn.Parameter(torch.ones(self.d_inner // 2, device=device))
        self.D._no_weight_decay = True
        self.D_f = nn.Parameter(torch.ones(self.d_inner // 2, device=device))
        self.D_f._no_weight_decay = True
        self.D_d = nn.Parameter(torch.ones(self.d_inner // 2, device=device))
        self.D_d._no_weight_decay = True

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
        self.conv1d_x_f = nn.Conv1d(
            in_channels=self.d_inner // 2,
            out_channels=self.d_inner // 2,
            bias=conv_bias // 2,
            kernel_size=d_conv,
            groups=self.d_inner // 2,
            **factory_kwargs,
        )
        self.conv1d_x_d = nn.Conv1d(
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

        # self.index = DetailedOrderPredictor()
        # self.index_1 = SemanticScanner(d_model)
        # self.index_2 = SemanticScanner(d_model)

    def forward(self, hidden_states):
        """
        hidden_states: (B, L, D)
        Returns: same shape as hidden_states
        """
        B, L, D = hidden_states.size()
        # index_01 = self.index_1(hidden_states[:, :L//2, :])
        # index_1 = index_01.unsqueeze(1).expand(B, D//2, L//2)
        # index_02 = self.index_2(hidden_states[:, L//2:, :])
        # index_2 = index_02.unsqueeze(1).expand(B, D//2, L//2)
        # reverse_index_1 = torch.argsort(index_01)
        # reverse_index_1 = reverse_index_1.unsqueeze(-1).expand(B, L//2, D//2)
        # reverse_index_2 = torch.argsort(index_02)
        # reverse_index_2 = reverse_index_2.unsqueeze(-1).expand(B, L//2, D//2)

        _, seqlen, _ = hidden_states.shape
        xz = self.in_proj(hidden_states)
        xz = rearrange(xz, "b l d -> b d l")
        x, z = xz.chunk(2, dim=1)
        x_f = x.flip([-1])
        # x1 = x[:, :, :L // 2]
        # x2 = x[:, :, L//2:]
        # x_f = torch.cat([x1.flip([-1]), x2.flip([-1])], dim=-1)
        # x_d = torch.cat([torch.gather(x1, dim=-1, index=index_1), torch.gather(x2, dim=-1, index=index_2)], dim=-1)

        A = -torch.exp(self.A_log.float())
        A_f = -torch.exp(self.A_log_f.float())
        # A_d = -torch.exp(self.A_log_d.float())

        x = F.silu(F.conv1d(input=x, weight=self.conv1d_x.weight, bias=self.conv1d_x.bias, padding='same',
                            groups=self.d_inner // 2))
        x_f = F.silu(F.conv1d(input=x_f, weight=self.conv1d_x_f.weight, bias=self.conv1d_x_f.bias, padding='same',
                            groups=self.d_inner // 2))
        # x_d = F.silu(F.conv1d(input=x_d, weight=self.conv1d_x_d.weight, bias=self.conv1d_x_d.bias, padding='same',
        #                     groups=self.d_inner // 2))

        z = F.silu(F.conv1d(input=z, weight=self.conv1d_z.weight, bias=self.conv1d_z.bias, padding='same',
                            groups=self.d_inner // 2))

        x_dbl = self.x_proj(rearrange(x, "b d l -> (b l) d"))  # [batch*num_patch, f_dim]
        x_dbl_f = self.x_proj_f(rearrange(x_f, "b d l -> (b l) d"))
        # x_dbl_d = self.x_proj_d(rearrange(x_d, "b d l -> (b l) d"))

        dt, B, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt_f, B_f, C_f = torch.split(x_dbl_f, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        # dt_d, B_d, C_d = torch.split(x_dbl_d, [self.dt_rank, self.d_state, self.d_state], dim=-1)

        dt = rearrange(self.dt_proj(dt), "(b l) d -> b d l", l=seqlen)
        dt_f = rearrange(self.dt_proj_f(dt_f), "(b l) d -> b d l", l=seqlen)
        # dt_d = rearrange(self.dt_proj_d(dt_d), "(b l) d -> b d l", l=seqlen)

        B = rearrange(B, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
        C = rearrange(C, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
        B_f = rearrange(B_f, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
        C_f = rearrange(C_f, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
        # B_d = rearrange(B_d, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
        # C_d = rearrange(C_d, "(b l) dstate -> b dstate l", l=seqlen).contiguous()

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
        y_f = selective_scan_fn(x_f,
                              dt_f,
                              A_f,
                              B_f,
                              C_f,
                              self.D_f.float(),
                              z=None,
                              delta_bias=self.dt_proj.bias.float(),
                              delta_softplus=True,
                              return_last_state=None)
        # y_d = selective_scan_fn(x_d,
        #                       dt_d,
        #                       A_d,
        #                       B_d,
        #                       C_d,
        #                       self.D_d.float(),
        #                       z=None,
        #                       delta_bias=self.dt_proj.bias.float(),
        #                       delta_softplus=True,
        #                       return_last_state=None)

        y = rearrange(y, "b d l -> b l d")
        y_f = y_f.flip([-1])
        y_f = rearrange(y_f, "b d l -> b l d")
        # y_f1, y_f2 = y_f[:, :L//2, :].flip([1]), y_f[:, L//2:, :].flip([1])
        # y_f = torch.cat([y_f1, y_f2], dim=1)
        # y_d = rearrange(y_d, "b d l -> b l d")
        # y_d1, y_d2 = y_d[:, :L//2, :], y_d[:, L//2:, :]
        # y_d = torch.cat([torch.gather(y_d1, dim=1, index=reverse_index_1), torch.gather(y_d2, dim=1, index=reverse_index_2)], dim=1)

        z = rearrange(z, "b d l -> b l d")

        y = self.norm(y, z) + self.norm(y_f, z)# + self.norm(y_d, z)

        out = self.out_proj(y)
        out = self.proj_drop(out)

        return out * self.scale