import torch
import torch.nn as nn
import torch.nn.functional as F
from adapter_module import MVFuser

class MambaFeatureEnhancementModule(nn.Module):
    """
    Mamba Feature Enhancement Module (MFE)

    This module accepts three types of input: visual features, audio features, and mixed features.
    It enhances the shared features across modalities while suppressing dissimilar features.

    Args:
        feature_dim (int): Dimension of input features
        reduction_ratio (int): Reduction ratio for average pooling, default=4
    """

    def __init__(self, feature_dim, reduction_ratio=4):
        super(MambaFeatureEnhancementModule, self).__init__()
        self.feature_dim = feature_dim
        self.reduction_ratio = reduction_ratio
        self.reduced_dim = feature_dim // reduction_ratio

        # Average pooling for dimensionality reduction
        self.avg_pool = nn.AdaptiveAvgPool1d(1)

        # Channel enhancement layers
        self.channel_enhance = nn.Sequential(
            nn.Linear(feature_dim, self.reduced_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.reduced_dim, feature_dim),
            nn.Sigmoid()
        )

    def forward(self, visual_features, audio_features, mixed_features):
        """
        Forward pass of MFE module

        Args:
            visual_features: Visual features from AMF, shape [B, T, D]
            audio_features: Audio features from AMF, shape [B, T, D]
            mixed_features: Mixed features from AMF, shape [B, T, D]

        Returns:
            enhanced_visual: Enhanced visual features, shape [B, T, D]
            enhanced_audio: Enhanced audio features, shape [B, T, D]
        """
        batch_size, time_steps, feature_dim = visual_features.shape

        # Step 1: Average pooling to reduce dimensionality
        # Reshape for pooling: [B, T, D] -> [B, D, T]
        visual_pooled = self.avg_pool(visual_features.transpose(1, 2)).squeeze(-1)  # [B, D]
        audio_pooled = self.avg_pool(audio_features.transpose(1, 2)).squeeze(-1)  # [B, D]

        # Step 2: Element-wise multiplication of corresponding time step features
        # For each time step, compute element-wise product between modalities
        enhanced_visual_list = []
        enhanced_audio_list = []

        for t in range(time_steps):
            # Get features at time step t
            visual_t = visual_features[:, t, :]  # [B, D]
            audio_t = audio_features[:, t, :]  # [B, D]

            # Element-wise multiplication to capture cross-modal similarity
            cross_modal_interaction = visual_t * audio_t  # [B, D]

            # Step 3: Transform into channel enhancement vectors via Sigmoid
            visual_enhancement = self.channel_enhance(cross_modal_interaction)  # [B, D]
            audio_enhancement = self.channel_enhance(cross_modal_interaction)  # [B, D]

            # Step 4: Channel-wise enhancement on original feature maps
            enhanced_visual_t = visual_t * visual_enhancement  # [B, D]
            enhanced_audio_t = audio_t * audio_enhancement  # [B, D]

            enhanced_visual_list.append(enhanced_visual_t.unsqueeze(1))
            enhanced_audio_list.append(enhanced_audio_t.unsqueeze(1))

        # Concatenate enhanced features across time dimension
        enhanced_visual = torch.cat(enhanced_visual_list, dim=1)  # [B, T, D]
        enhanced_audio = torch.cat(enhanced_audio_list, dim=1)  # [B, T, D]

        return enhanced_visual, enhanced_audio


class MFEModuleAlternative(nn.Module):
    """
    Alternative implementation of MFE module with global pooling approach

    This version uses global statistics to generate enhancement weights,
    which may be more computationally efficient.
    """

    def __init__(self, feature_dim):
        super(MFEModuleAlternative, self).__init__()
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

    def forward(self, visual_features, audio_features, mixed_features):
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

        cross_modal_features = visual_features * visual_features

        # cross_modal_features = self.mamba(cross_modal_features)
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


# Example usage and testing
if __name__ == "__main__":
    # Test parameters
    batch_size = 8
    time_steps = 10
    feature_dim = 256

    # Create sample inputs
    visual_features = torch.randn(batch_size, time_steps, feature_dim)
    audio_features = torch.randn(batch_size, time_steps, feature_dim)
    mixed_features = torch.randn(batch_size, time_steps, feature_dim)

    # Initialize MFE module
    mfe = MFEModuleAlternative(feature_dim=feature_dim)

    # Forward pass
    enhanced_visual = mfe(visual_features, audio_features, mixed_features)
    enhanced_audio = mfe(audio_features, visual_features, mixed_features)

    print(f"Input visual features shape: {visual_features.shape}")
    print(f"Input audio features shape: {audio_features.shape}")
    print(f"Enhanced visual features shape: {enhanced_visual.shape}")
    print(f"Enhanced audio features shape: {enhanced_audio.shape}")

    # Verify that enhancement is applied (values should be different from input)
    print(f"\nVerification:")
    print(f"Visual features changed: {not torch.equal(visual_features, enhanced_visual)}")
    print(f"Audio features changed: {not torch.equal(audio_features, enhanced_audio)}")