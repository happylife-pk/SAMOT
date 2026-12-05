"""Paper Eq. (2)/(3) state scores for an isolated SAMOT continuation.

No parameters or persistent buffers are introduced. The leading dimension is
chronological frames from one video; all remaining feature dimensions participate
in the norms/cosine before any spatial pooling. Existing ADSM enhancements remain
outside this helper.
"""
from typing import NamedTuple, Optional

import torch
import torch.nn.functional as F


class StateScores(NamedTuple):
    s_modality: torch.Tensor
    s_diff: torch.Tensor

    def legacy_router_order(self):
        # The inherited two-column router was trained in [modality, diff] order.
        # Retain that order; the paper writes [diff, modality], which is an
        # equivalent input permutation only if its weight columns are permuted.
        return torch.cat((self.s_modality, self.s_diff), dim=-1)


def paper_state_scores(
    raw_visual: torch.Tensor,
    conditioned_visual: torch.Tensor,
    previous_raw: Optional[torch.Tensor] = None,
    previous_conditioned: Optional[torch.Tensor] = None,
    epsilon: float = 1e-6,
) -> StateScores:
    """Return Eq. (2)/(3) as [frames, 1] tensors.

    Previous tensors contain exactly the final frame of the preceding chunk.
    If absent, the first temporal score is zero. Within a chunk, frame t uses
    frame t-1 with gradients intact; the caller detaches cross-chunk context.
    Epsilon only protects singular/near-zero norm denominators. Scores are not
    halved, clipped to [0, 1], or normalized across frames.
    """
    if raw_visual.ndim < 2 or raw_visual.shape != conditioned_visual.shape:
        raise ValueError('Expected equally shaped [frames, ...features] tensors')
    if raw_visual.shape[0] == 0 or raw_visual[0].numel() == 0:
        raise ValueError('Empty frame/feature axes are unsupported')
    if not raw_visual.is_floating_point() or not conditioned_visual.is_floating_point():
        raise TypeError('State features must be floating point')
    if raw_visual.device != conditioned_visual.device or raw_visual.dtype != conditioned_visual.dtype:
        raise ValueError('Raw and conditioned features must share device and dtype')
    if epsilon <= 0:
        raise ValueError('epsilon must be positive')
    if (previous_raw is None) != (previous_conditioned is None):
        raise ValueError('Both previous feature streams must be present or absent')

    first_frame = previous_raw is None
    if first_frame:
        previous_raw = raw_visual[:1].detach()
        previous_conditioned = conditioned_visual[:1].detach()
    elif previous_raw.shape != raw_visual[:1].shape or previous_conditioned.shape != conditioned_visual[:1].shape:
        raise ValueError('Previous context must contain one matching full frame')

    raw_previous = torch.cat((previous_raw, raw_visual[:-1]), dim=0)
    conditioned_previous = torch.cat((previous_conditioned, conditioned_visual[:-1]), dim=0)
    raw_flat = raw_visual.flatten(1)
    conditioned_flat = conditioned_visual.flatten(1)
    raw_change = (raw_visual - raw_previous).flatten(1).abs().amax(dim=-1, keepdim=True)
    conditioned_change = (conditioned_visual - conditioned_previous).flatten(1).abs().amax(dim=-1, keepdim=True)
    denominator = torch.maximum(
        raw_flat.abs().amax(dim=-1, keepdim=True),
        conditioned_flat.abs().amax(dim=-1, keepdim=True),
    ).clamp_min(epsilon)
    s_modality = torch.maximum(raw_change, conditioned_change) / denominator
    if first_frame:
        present = torch.cat((s_modality.new_zeros((1, 1)), s_modality.new_ones((s_modality.shape[0] - 1, 1))))
        s_modality = s_modality * present
    s_diff = 1.0 - F.cosine_similarity(raw_flat, conditioned_flat, dim=-1, eps=epsilon).unsqueeze(-1)
    return StateScores(s_modality=s_modality, s_diff=s_diff)
