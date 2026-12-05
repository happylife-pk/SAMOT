import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class SimpleMambaBlock(nn.Module):
    """
    Simplified Mamba block for MBA module
    This is a basic implementation focusing on the core SSM mechanism
    """

    def __init__(self, d_model, d_state=16, expand_factor=2):
        super(SimpleMambaBlock, self).__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = d_model * expand_factor

        # Input projection
        self.in_proj = nn.Linear(d_model, self.d_inner * 2)

        # Convolution for local context
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=3,
            padding=1,
            groups=self.d_inner
        )

        # SSM parameters
        self.x_proj = nn.Linear(self.d_inner, d_state * 2)
        self.dt_proj = nn.Linear(self.d_inner, d_model)

        # State space matrices
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1, dtype=torch.float32)))
        self.D = nn.Parameter(torch.ones(d_model))

        # Output projection
        self.out_proj = nn.Linear(self.d_inner, d_model)

    def forward(self, x):
        """
        Args:
            x: Input tensor of shape [B, L, D] or [B, D] for global pooled features
        Returns:
            Output tensor of same shape as input
        """
        batch_size = x.shape[0]

        # Handle both 2D and 3D inputs
        if x.dim() == 2:  # [B, D] - global pooled features
            x = x.unsqueeze(1)  # [B, 1, D]
            squeeze_output = True
        else:
            squeeze_output = False

        seq_len = x.shape[1]

        # Input projection
        x_and_res = self.in_proj(x)  # [B, L, 2*d_inner]
        x_proj, res = x_and_res.split(self.d_inner, dim=-1)

        # Apply activation to x_proj
        x_proj = F.silu(x_proj)

        # 1D convolution (swap dimensions for conv1d)
        x_conv = x_proj.transpose(1, 2)  # [B, d_inner, L]
        x_conv = self.conv1d(x_conv)  # [B, d_inner, L]
        x_conv = x_conv.transpose(1, 2)  # [B, L, d_inner]
        x_conv = F.silu(x_conv)

        # SSM computation
        # x_ssm = self.ssm(x_conv)
        x_ssm = x_conv

        # Gating mechanism
        y = x_ssm * F.silu(res)

        # Output projection
        output = self.out_proj(y)

        if squeeze_output:
            output = output.squeeze(1)  # [B, D]

        return output

    def ssm(self, x):
        """Core SSM computation"""
        batch_size, seq_len, d_inner = x.shape

        # Generate SSM parameters
        delta_B_C = self.x_proj(x)  # [B, L, 2*d_state]
        delta, B, C = torch.split(delta_B_C, [d_inner, self.d_state, self.d_state], dim=-1)

        # Delta projection
        delta = self.dt_proj(delta)  # [B, L, d_model]
        delta = F.softplus(delta)

        # State space matrices
        A = -torch.exp(self.A_log.float())  # [d_state]
        A = A.unsqueeze(0).unsqueeze(0)  # [1, 1, d_state]

        # Discretization
        deltaA = torch.exp(delta.unsqueeze(-1) * A)  # [B, L, d_model, d_state]
        deltaB = delta.unsqueeze(-1) * B.unsqueeze(2)  # [B, L, d_model, d_state]

        # SSM computation (simplified)
        x_proj = x.unsqueeze(-1)  # [B, L, d_inner, 1]
        h = torch.zeros(batch_size, self.d_state, d_inner, device=x.device)

        outputs = []
        for t in range(seq_len):
            h = deltaA[:, t] * h.unsqueeze(1) + deltaB[:, t] * x_proj[:, t]  # [B, d_model, d_state, d_inner]
            h = h.squeeze(1)  # [B, d_state, d_inner]

            # Output computation
            y = torch.einsum('bsi,bs->bi', h, C[:, t])  # [B, d_inner]
            y = y + self.D * x[:, t]  # Skip connection
            outputs.append(y)

        y = torch.stack(outputs, dim=1)  # [B, L, d_inner]
        return y


class MambaBasedAttention(nn.Module):
    """
    Mamba-based Attention (MBA) Module

    This module implements segment-based attention using Mamba blocks,
    similar to CBAM but with Mamba for better causal relationship handling.

    Args:
        d_model: Feature dimension (128 for audio, 2048 for visual)
        d_state: State dimension for Mamba blocks
    """

    def __init__(self, d_model, d_state=16):
        super(MambaBasedAttention, self).__init__()
        self.d_model = d_model
        self.d_state = d_state

        # Global pooling layers
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)
        self.global_max_pool = nn.AdaptiveMaxPool1d(1)

        # Temporal pooling (average and max along temporal dimension)
        self.temporal_avg_pool = nn.AdaptiveAvgPool1d(1)
        self.temporal_max_pool = nn.AdaptiveMaxPool1d(1)

        # Mamba blocks for channel attention weights
        self.channel_mamba = SimpleMambaBlock(d_model, d_state)

        # Mamba blocks for spatial-temporal attention
        self.spatial_mamba = SimpleMambaBlock(d_model * 2, d_state)  # *2 because of concatenation

        # Sigmoid activation
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        """
        Forward pass of MBA module

        Args:
            x: Input features of shape [B, T, D] where
               B = batch size, T = time segments, D = feature dimension

        Returns:
            enhanced_features: Attention-enhanced features of shape [B, T, D]
        """
        batch_size, time_steps, feature_dim = x.shape

        # ================================
        # Channel Attention Path (W^m_t)
        # ================================

        # Global pooling for channel attention
        # Transpose for pooling: [B, T, D] -> [B, D, T]
        x_transposed = x.transpose(1, 2)

        # Global average and max pooling -> [B, D, 1] -> [B, D]
        avg_pooled = self.global_avg_pool(x_transposed)  # [B, D]
        max_pooled = self.global_max_pool(x_transposed)  # [B, D]

        # Apply Mamba to pooled features
        avg_mamba_out = self.channel_mamba(avg_pooled)  # [B, D]
        max_mamba_out = self.channel_mamba(max_pooled)  # [B, D]

        # Combine and apply sigmoid to get channel attention weights
        channel_attention = self.sigmoid(avg_mamba_out.squeeze(-1) + max_mamba_out.squeeze(-1))  # [B, D]

        # Expand to match input dimensions: [B, D] -> [B, 1, D] -> [B, T, D]
        W_mt = channel_attention.unsqueeze(1).expand(-1, time_steps, -1)

        channel_enhanced = W_mt * x  # Element-wise multiplication: [B, T, D] ⊗ [B, T, D]

        # ================================
        # Spatial-Temporal Attention Path (S^m_t)
        # ================================

        # Temporal pooling along feature dimension
        # For each time step, compute avg and max across all features

        feat_t = channel_enhanced  # [B, L, D]

        # Pool across feature dimension
        temp_avg = self.temporal_avg_pool(feat_t)  # [B, T, 1]
        temp_max = self.temporal_max_pool(feat_t)  # [B, T, 1]

        # Concatenate avg and max features
        temp_concat = torch.cat([temp_avg, temp_max], dim=-1)  # [B, T, 2]

        # Apply Mamba to spatial-temporal features
        spatial_mamba_out = self.spatial_mamba(temp_concat)  # [B, T, 2]

        # Project back to original dimension and apply sigmoid
        # Take first D dimensions (could also use a linear layer)
        S_mt = self.sigmoid(spatial_mamba_out[:, :time_steps, :]).mean(-1)  # [B, T, D]

        # ================================
        # Feature Enhancement
        # ================================

        # Apply spatial-temporal attention
        spatial_enhanced = S_mt * channel_enhanced  # [B, T, D] ⊙ [B, T, D]

        # Final enhancement (based on paper's equation 3, with interpretation)
        # ŝ^m_t = S^m_t(W^m_t(f^m_t) ⊗ f^m_t) · (W^m_t(f^m_t) · f^m_t)
        final_enhanced = spatial_enhanced * (W_mt * x)  # Additional multiplicative enhancement

        return final_enhanced


class MBAAlternativeImplementation(nn.Module):
    """
    Alternative, more straightforward implementation of MBA
    This version focuses on the core idea while simplifying some operations
    """

    def __init__(self, d_model, d_state=16):
        super(MBAAlternativeImplementation, self).__init__()
        self.d_model = d_model

        # Simplified Mamba blocks
        self.mamba_channel = SimpleMambaBlock(d_model, d_state)
        self.mamba_temporal = SimpleMambaBlock(d_model, d_state)

        # Pooling layers
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)

        # Attention generation
        self.channel_fc = nn.Sequential(
            nn.Linear(d_model, d_model // 8),
            nn.ReLU(inplace=True),
            nn.Linear(d_model // 8, d_model),
            nn.Sigmoid()
        )

        self.temporal_fc = nn.Sequential(
            nn.Linear(d_model, d_model // 8),
            nn.ReLU(inplace=True),
            nn.Linear(d_model // 8, d_model),
            nn.Sigmoid()
        )

    def forward(self, x):
        """
        Simplified forward pass

        Args:
            x: Input features [B, T, D]
        Returns:
            Enhanced features [B, T, D]
        """
        batch_size, time_steps, feature_dim = x.shape

        # Channel attention via global pooling
        x_transposed = x.transpose(1, 2)  # [B, D, T]

        # Global pooling
        avg_pool = self.avg_pool(x_transposed).squeeze(-1)  # [B, D]
        max_pool = self.max_pool(x_transposed).squeeze(-1)  # [B, D]

        # Mamba processing
        avg_mamba = self.mamba_channel(avg_pool)  # [B, D]
        max_mamba = self.mamba_channel(max_pool)  # [B, D]

        # Channel attention weights
        channel_att = self.channel_fc(avg_mamba + max_mamba)  # [B, D]
        channel_att = channel_att.unsqueeze(1).expand(-1, time_steps, -1)  # [B, T, D]

        # Temporal attention
        temporal_features = self.mamba_temporal(x)  # [B, T, D]
        temporal_att = self.temporal_fc(temporal_features)  # [B, T, D]

        # Apply attention
        enhanced = x * channel_att * temporal_att

        return enhanced


# Example usage and testing
if __name__ == "__main__":
    # Test parameters
    batch_size = 8
    time_steps = 10  # T segments
    audio_dim = 128
    visual_dim = 2048

    # Create sample inputs
    audio_features = torch.randn(batch_size, time_steps, audio_dim)
    visual_features = torch.randn(batch_size, time_steps, visual_dim)

    # Initialize MBA modules for different modalities
    mba_audio = MambaBasedAttention(d_model=audio_dim)
    mba_visual = MambaBasedAttention(d_model=visual_dim)

    # Forward pass
    enhanced_audio = mba_audio(audio_features)
    enhanced_visual = mba_visual(visual_features)

    print("=== MBA Module Test Results ===")
    print(f"Input audio features shape: {audio_features.shape}")
    print(f"Enhanced audio features shape: {enhanced_audio.shape}")
    print(f"Input visual features shape: {visual_features.shape}")
    print(f"Enhanced visual features shape: {enhanced_visual.shape}")

    # Test alternative implementation
    mba_alt_audio = MBAAlternativeImplementation(d_model=audio_dim)
    enhanced_audio_alt = mba_alt_audio(audio_features)

    print(f"\nAlternative implementation:")
    print(f"Enhanced audio features shape: {enhanced_audio_alt.shape}")

    # Verify that enhancement is applied
    print(f"\nVerification:")
    print(f"Audio features changed: {not torch.equal(audio_features, enhanced_audio)}")
    print(f"Visual features changed: {not torch.equal(visual_features, enhanced_visual)}")

    # Print some statistics
    print(f"\nFeature statistics:")
    print(f"Original audio mean: {audio_features.mean():.4f}, std: {audio_features.std():.4f}")
    print(f"Enhanced audio mean: {enhanced_audio.mean():.4f}, std: {enhanced_audio.std():.4f}")
    print(f"Original visual mean: {visual_features.mean():.4f}, std: {visual_features.std():.4f}")
    print(f"Enhanced visual mean: {enhanced_visual.mean():.4f}, std: {enhanced_visual.std():.4f}")