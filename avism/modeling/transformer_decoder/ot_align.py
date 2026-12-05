"""
OT-based Local Cross-modal Alignment Module
基于最优传输的局部跨模态对齐模块（AlignMamba论文Section 3.2）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class OTLocalAlignment(nn.Module):
    """
    Optimal Transport-based Local Cross-modal Alignment

    使用简化的最优传输方法在token级别建立跨模态对应关系
    """

    def __init__(self, feature_dim=None, normalize=True):
        """
        Args:
            feature_dim: 特征维度（可选，用于验证）
            normalize: 是否对特征进行L2归一化
        """
        super().__init__()
        self.feature_dim = feature_dim
        self.normalize = normalize

    def compute_cost_matrix(self, X_source, X_target):
        """
        计算成本矩阵（公式3）
        使用余弦距离：C(i,j) = 1 - cosine_similarity(X_source[i], X_target[j])

        Args:
            X_source: [batch_size, T_source, d] 源模态特征
            X_target: [batch_size, T_target, d] 目标模态特征

        Returns:
            cost_matrix: [batch_size, T_source, T_target] 成本矩阵
        """
        if self.normalize:
            # L2归一化
            X_source = F.normalize(X_source, p=2, dim=-1)
            X_target = F.normalize(X_target, p=2, dim=-1)

        # 计算余弦相似度：[batch_size, T_source, T_target]
        # cosine_sim = X_source @ X_target^T
        cosine_similarity = torch.bmm(X_source, X_target.transpose(1, 2))

        # 转换为余弦距离
        cost_matrix = 1.0 - cosine_similarity

        # 确保非负（数值稳定性）
        # cost_matrix = torch.clamp(cost_matrix, min=0.0)

        return cost_matrix

    def solve_relaxed_ot(self, cost_matrix):
        """
        求解简化的最优传输问题，使用 softmax 近似软 min

        Args:
            cost_matrix: [batch_size, T_source, T_target]

        Returns:
            transport_matrix: [batch_size, T_source, T_target] 传输矩阵
        """
        batch_size, T_source, T_target = cost_matrix.shape

        # 计算软概率：softmax(-C / ε) 沿目标维度 (dim=2)
        # 这为每个源 token 提供到所有目标 token 的软分配概率 (sum to 1 per row)
        soft_prob = F.softmax(-cost_matrix / 0.1, dim=2)

        # 缩放以匹配原 scaling：每个行的和变为 1/T_source
        transport_matrix = soft_prob

        return transport_matrix

    def apply_transport(self, transport_matrix, X_source):
        """
        应用传输矩阵进行特征对齐（公式6）
        X_aligned = M^T @ X_source

        Args:
            transport_matrix: [batch_size, T_source, T_target]
            X_source: [batch_size, T_source, d]

        Returns:
            X_aligned: [batch_size, T_target, d] 对齐后的特征
        """
        # M^T @ X_source
        # [batch_size, T_target, T_source] @ [batch_size, T_source, d]
        # -> [batch_size, T_target, d]
        X_aligned = torch.bmm(transport_matrix.transpose(1, 2), X_source)

        return X_aligned

    def forward(self, X_source, X_target, return_transport_matrix=False):
        """
        完整的OT对齐流程

        Args:
            X_source: [batch_size, T_source, d] 源模态特征（如视频/音频）
            X_target: [batch_size, T_target, d] 目标模态特征（如语言）
            return_transport_matrix: 是否返回传输矩阵（用于可视化）

        Returns:
            X_aligned: [batch_size, T_target, d] 对齐后的源模态特征
            transport_matrix: [batch_size, T_source, T_target] (可选) 传输矩阵
        """
        # 步骤1：计算成本矩阵
        cost_matrix = self.compute_cost_matrix(X_source, X_target)

        # 步骤2：求解传输矩阵
        transport_matrix = self.solve_relaxed_ot(cost_matrix)

        # 步骤3：应用传输矩阵
        X_aligned = self.apply_transport(transport_matrix, X_source)

        if return_transport_matrix:
            return X_aligned, transport_matrix
        else:
            return X_aligned