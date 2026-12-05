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

import math
import torch
from torch.nn import functional as F
from einops import rearrange
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
from avism.modeling.transformer_decoder.adapter_module import MVFuser
from .formula_scores import paper_state_scores


def centered_singlebias(module, x, flat_delta, A, B, C, z_tokens, seqlen, scan, role):
    """Physical dt=softplus(W*dt+b), versus inherited softplus(W*dt+2b).

    Includes the same D*x, gated norm and out_proj. Removing D*x before nonlinear
    norm would define another function, so it is intentionally retained here.
    z_tokens is already in [batch,length,channels] layout after the old scan.
    """
    module._centered_scan_role = role
    dt = rearrange(F.linear(flat_delta, module.dt_proj.weight, bias=None),
                   '(b l) d -> b d l', l=seqlen)
    y = scan(x, dt, A, B, C, module.D.float(), z=None,
             delta_bias=module.dt_proj.bias.float(), delta_softplus=True,
             return_last_state=None)
    y = rearrange(y, 'b d l -> b l d')
    y = module.norm(y, z_tokens)
    return module.out_proj(y)


class StateAwareAdapter(MVFuser):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.state_router_residual = torch.nn.Linear(2, 3)
        self.history_residual = torch.nn.Linear(16, 16)
        for layer in (self.state_router_residual, self.history_residual):
            torch.nn.init.zeros_(layer.weight)
            torch.nn.init.zeros_(layer.bias)
        self.residual_enabled = True
        self.freeze_ema_updates = True
        self.collect_formula_score_diagnostics = True
        self._centered_gain = 1000.
        self._scan_direction = 0
        self._previous_context = {}

    def temporal_context(self, visual, audio, raw_visual, conditioned_visual):
        # Keep the previous pooled visual/audio history exactly as in the parent.
        # Full-resolution score context uses a separate key in the same resettable
        # dictionary, so the existing per-video reset clears both histories.
        direction = self._scan_direction
        previous = self._previous_context.get(direction)
        present = visual.new_ones((visual.shape[0], 1))
        if previous is None:
            pv0, pa0 = visual[:1].detach(), audio[:1].detach()
            present[0] = 0
        else:
            pv0, pa0 = previous
        pv = torch.cat((pv0, visual[:-1]), dim=0)
        pa = torch.cat((pa0, audio[:-1]), dim=0)
        score_key = ('paper_state_scores', direction)
        previous_scores = self._previous_context.get(score_key)
        previous_raw, previous_conditioned = (None, None) if previous_scores is None else previous_scores
        scores = paper_state_scores(raw_visual, conditioned_visual, previous_raw, previous_conditioned)
        state_scores = scores.legacy_router_order()
        # Clone only the final frame: a detached view would retain storage for
        # the entire full-resolution chunk until the next call.
        self._previous_context[score_key] = (raw_visual[-1:].detach().clone(), conditioned_visual[-1:].detach().clone())
        self._previous_context[direction] = (visual[-1:].detach(), audio[-1:].detach())
        if getattr(self, 'collect_formula_score_diagnostics', False):
            # Detached, bounded last-call snapshot only. No item(), CPU copy, or
            # device synchronization in the training forward path.
            self._formula_score_diagnostics = state_scores[:64].detach().clone()
        return state_scores, pv + pa, present

    def forward(self, hidden_states, cond=None):
        """
        hidden_states: (B, L, D)
        Returns: same shape as hidden_states
        """
        correction_input = None
        _, seqlen, _ = hidden_states.shape
        # Preserve the pre-audio visual stream for paper Eq. (2)/(3).
        score_raw_visual = hidden_states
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
            # Legacy base: original router/history, before BOTH new residuals.
            base_lambdas = F.softmax(logits, dim=-1)
            delta0 = (base_lambdas[:, 0:1] * dv + base_lambdas[:, 1:2] * da + base_lambdas[:, 2:3] * dh).clamp(-self.delta_max, self.delta_max)
            if hasattr(self, '_centered_audit'):
                self._centered_audit.base(self, base_lambdas, delta0)
            if self.residual_enabled:
                state_scores, previous_av, present = self.temporal_context(
                    Vg, Ag, score_raw_visual, hidden_states)
                logits = logits + self.state_router_residual(state_scores)
                previous_delta = torch.tanh(self.delta_h_mlp(previous_av))
                dh = dh + self.history_residual(previous_delta) * present
            lambdas = F.softmax(logits, dim=-1)                  # (B,3)
            lv = lambdas[:, 0:1]; la = lambdas[:, 1:2]; lh = lambdas[:, 2:3]
            delta_adapt = (lv * dv + la * da + lh * dh).clamp(-self.delta_max, self.delta_max)  # (B, R)

            # Broadcast-add to dt_raw along sequence length
            dt_raw = dt_raw.view(Bsz, seqlen, self.dt_rank)
            dt_theta = (dt_raw + delta_adapt.unsqueeze(1)).view(Bsz * seqlen, self.dt_rank)
            dt_raw = (dt_raw + delta0.unsqueeze(1)).view(Bsz * seqlen, self.dt_rank)
            correction_input = (dt_theta, dt_raw)
        else:
            dt_raw = dt_raw

        # Project dt to channel dimension and continue SSM
        dt = rearrange(self.dt_proj(dt_raw), "(b l) d -> b d l", l=seqlen)
        B = rearrange(B, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
        C = rearrange(C, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
        self._centered_scan_role = 'old_doublebias'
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
        if self.use_adaptive_delta and self.training and not self.freeze_ema_updates:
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

        base_output = out * self.scale
        if correction_input is None:
            return base_output
        dt_theta, dt_zero = correction_input
        # Both paths share x/z/A/B/C/D and current feature graph. No detach or
        # dropout: the only random operation remains the original proj_drop.
        corrected_theta = centered_singlebias(self, x, dt_theta, A, B, C, z,
                                               seqlen, selective_scan_fn, 'corrected_theta')
        corrected_zero = centered_singlebias(self, x, dt_zero, A, B, C, z,
                                              seqlen, selective_scan_fn, 'corrected_zero')
        correction = self._centered_gain * (corrected_theta - corrected_zero)
        if hasattr(self, '_centered_audit'):
            self._centered_audit.output(self, base_output, corrected_theta, corrected_zero, correction)
        return base_output + correction
