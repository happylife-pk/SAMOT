"""
Improved OT-based Local Cross-modal Alignment Module with Sinkhorn Algorithm
改进的OT对齐模块：使用Sinkhorn算法实现软对齐
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinkhornOTAlignment(nn.Module):
    """
    Optimal Transport-based Local Cross-modal Alignment with Sinkhorn Algorithm

    使用Sinkhorn算法求解最优传输问题，实现软对齐而非硬匹配
    """

    def __init__(
            self,
            feature_dim=None,
            normalize=True,
            sinkhorn_iterations=10,
            temperature=0.01,
            epsilon=1e-8,
            use_log_domain=True
    ):
        """
        Args:
            feature_dim: 特征维度（可选，用于验证）
            normalize: 是否对特征进行L2归一化
            sinkhorn_iterations: Sinkhorn迭代次数（默认10次通常足够）
            temperature: 温度系数，控制分布的平滑度（越小越接近硬匹配）
            epsilon: 数值稳定性的小常数
            use_log_domain: 是否在对数域进行计算（提高数值稳定性）
        """
        super().__init__()
        self.feature_dim = feature_dim
        self.normalize = normalize
        self.sinkhorn_iterations = sinkhorn_iterations
        self.temperature = temperature
        self.epsilon = epsilon
        self.use_log_domain = use_log_domain
        self.cost_type = 'cosine'

    def compute_cost_matrix(self, X_source, X_target):
        """
        计算成本矩阵（改进版，支持多种距离和投影）

        Args:
            X_source: [batch_size, T_source, d] 源模态特征
            X_target: [batch_size, T_target, d] 目标模态特征

        Returns:
            cost_matrix: [batch_size, T_source, T_target] 成本矩阵
        """

        if self.normalize:
            # L2归一化，添加epsilon防止除零
            X_source = F.normalize(X_source, p=2, dim=-1, eps=self.epsilon)
            X_target = F.normalize(X_target, p=2, dim=-1, eps=self.epsilon)

        if self.cost_type == 'cosine':
            # 计算余弦相似度：[batch_size, T_source, T_target]
            similarity = torch.bmm(X_source, X_target.transpose(1, 2))
            # 转换为余弦距离
            cost_matrix = 1.0 - similarity
        elif self.cost_type == 'euclidean':
            # 欧几里得距离：||x - y||^2
            # 使用广播计算
            X_source_exp = X_source.unsqueeze(2)  # [B, T_s, 1, d]
            X_target_exp = X_target.unsqueeze(1)  # [B, 1, T_t, d]
            cost_matrix = torch.sum((X_source_exp - X_target_exp) ** 2, dim=-1)  # [B, T_s, T_t]
        elif self.cost_type == 'manhattan':
            # 曼哈顿距离：||x - y||_1
            X_source_exp = X_source.unsqueeze(2)
            X_target_exp = X_target.unsqueeze(1)
            cost_matrix = torch.sum(torch.abs(X_source_exp - X_target_exp), dim=-1)
        else:
            raise ValueError(f"Unsupported cost_type: {self.cost_type}")

        return cost_matrix

    def sinkhorn_algorithm(self, cost_matrix, a=None, b=None):
        """
        Sinkhorn算法求解最优传输问题

        实现论文中的relaxed OT：
        - 保留行和约束：每行和为 1/T_source
        - 放松列和约束：允许不均匀分布

        Args:
            cost_matrix: [batch_size, T_source, T_target] 成本矩阵
            a: [batch_size, T_source] 源分布（默认为均匀分布）
            b: [batch_size, T_target] 目标分布（默认为均匀分布）

        Returns:
            transport_matrix: [batch_size, T_source, T_target] 传输矩阵
        """
        batch_size, T_source, T_target = cost_matrix.shape
        device = cost_matrix.device

        # 初始化边际分布（均匀分布）
        if a is None:
            a = torch.ones(batch_size, T_source, device=device) / T_source
        if b is None:
            b = torch.ones(batch_size, T_target, device=device) / T_target

        if self.use_log_domain:
            # 在对数域进行计算，提高数值稳定性
            transport_matrix = self._sinkhorn_log_domain(cost_matrix, a, b)
        else:
            # 标准Sinkhorn算法
            transport_matrix = self._sinkhorn_standard(cost_matrix, a, b)

        return transport_matrix

    def _sinkhorn_standard(self, cost_matrix, a, b):
        """
        标准Sinkhorn算法（在概率域计算）

        迭代更新：
        1. u <- a / (K @ v)
        2. v <- b / (K^T @ u)
        其中 K = exp(-C / temperature)
        """
        batch_size, T_source, T_target = cost_matrix.shape

        # 计算Gibbs核：K = exp(-C / λ)
        K = torch.exp(-cost_matrix / self.temperature)

        # 初始化对偶变量
        u = torch.ones(batch_size, T_source, 1, device=cost_matrix.device)
        v = torch.ones(batch_size, T_target, 1, device=cost_matrix.device)

        # Sinkhorn迭代
        for _ in range(self.sinkhorn_iterations):
            # 更新 u: u = a / (K @ v)
            u = a.unsqueeze(2) / (torch.bmm(K, v) + self.epsilon)

            # 更新 v: v = b / (K^T @ u)
            v = b.unsqueeze(2) / (torch.bmm(K.transpose(1, 2), u) + self.epsilon)

        # 计算传输矩阵：P = diag(u) @ K @ diag(v)
        transport_matrix = u * K * v.transpose(1, 2)

        return transport_matrix

    def _sinkhorn_log_domain(self, cost_matrix, a, b):
        """
        对数域Sinkhorn算法（数值更稳定）

        使用log-sum-exp技巧避免数值下溢
        迭代更新：
        1. log_u <- log_a - log_sum_exp(log_K + log_v)
        2. log_v <- log_b - log_sum_exp(log_K^T + log_u)
        """
        batch_size, T_source, T_target = cost_matrix.shape

        # 转换到对数域
        log_a = torch.log(a + self.epsilon).unsqueeze(2)  # [B, T_source, 1]
        log_b = torch.log(b + self.epsilon).unsqueeze(2)  # [B, T_target, 1]
        log_K = -cost_matrix / self.temperature  # [B, T_source, T_target]

        # 初始化对偶变量（在对数域）
        log_u = torch.zeros(batch_size, T_source, 1, device=cost_matrix.device)
        log_v = torch.zeros(batch_size, T_target, 1, device=cost_matrix.device)

        # Sinkhorn迭代
        for _ in range(self.sinkhorn_iterations):
            # 更新 log_u
            log_sum_exp_v = torch.logsumexp(log_K + log_v.transpose(1, 2), dim=2, keepdim=True)
            log_u = log_a - log_sum_exp_v

            # 更新 log_v
            log_sum_exp_u = torch.logsumexp(log_K.transpose(1, 2) + log_u.transpose(1, 2), dim=2, keepdim=True)
            log_v = log_b - log_sum_exp_u

        # 计算传输矩阵：P = exp(log_u + log_K + log_v^T)
        log_transport = log_u + log_K + log_v.transpose(1, 2)
        transport_matrix = torch.exp(log_transport)

        return transport_matrix

    def apply_transport(self, transport_matrix, X_source):
        """
        应用传输矩阵进行特征对齐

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
            X_source: [batch_size, T_source, d] 源模态特征
            X_target: [batch_size, T_target, d] 目标模态特征
            return_transport_matrix: 是否返回传输矩阵

        Returns:
            X_aligned: [batch_size, T_target, d] 对齐后的源模态特征
            transport_matrix: [batch_size, T_source, T_target] (可选) 传输矩阵
        """
        # 步骤1：计算成本矩阵
        cost_matrix = self.compute_cost_matrix(X_source, X_target)

        # 步骤2：使用Sinkhorn算法求解传输矩阵
        transport_matrix = self.sinkhorn_algorithm(cost_matrix)

        X_aligned = self.apply_transport(transport_matrix, X_source)

        if return_transport_matrix:
            return X_aligned, transport_matrix
        else:
            return X_aligned


class RelaxedSinkhornOTAlignment(SinkhornOTAlignment):
    """
    Relaxed OT Alignment - 只约束行和，放松列和

    这个版本更符合论文中提到的relaxed formulation（公式4）
    """

    def sinkhorn_algorithm(self, cost_matrix, a=None, b=None):
        """
        Relaxed Sinkhorn算法

        只强制行和约束：sum_j M(i,j) = 1/T_source
        不强制列和约束，允许目标特征接收不同数量的源特征
        """
        batch_size, T_source, T_target = cost_matrix.shape
        device = cost_matrix.device

        # 初始化源分布（必须满足的约束）
        if a is None:
            a = torch.ones(batch_size, T_source, device=device) / T_source

        # 目标分布设为宽松分布，给予更大的接收能力
        if b is None:
            # 使用更大的初始值，允许列和超过均匀分布
            b = torch.ones(batch_size, T_target, device=device) * 2.0 / T_target

        if self.use_log_domain:
            transport_matrix = self._relaxed_sinkhorn_log_domain(cost_matrix, a, b)
        else:
            transport_matrix = self._relaxed_sinkhorn_standard(cost_matrix, a, b)

        return transport_matrix

    def _relaxed_sinkhorn_standard(self, cost_matrix, a, b):
        """
        Relaxed版本的标准Sinkhorn算法

        减少迭代次数，只严格约束行和
        """
        batch_size, T_source, T_target = cost_matrix.shape

        # 计算Gibbs核
        K = torch.exp(-cost_matrix / self.temperature)

        # 初始化对偶变量
        u = torch.ones(batch_size, T_source, 1, device=cost_matrix.device)

        # 只更新u（强制行和约束），v保持固定或少量更新
        for i in range(self.sinkhorn_iterations):
            # 更新 u: u = a / (K @ 1)
            u = a.unsqueeze(2) / (K.sum(dim=2, keepdim=True) + self.epsilon)

            # 每2次迭代才更新一次v（放松列和约束）
            if i % 2 == 0:
                v_sum = K.transpose(1, 2).bmm(u)
                # 使用软更新，不完全满足列和约束
                v = b.unsqueeze(2) / (v_sum + self.epsilon)
                v = 0.5 * v + 0.5  # 混合，避免过度约束
            else:
                v = torch.ones(batch_size, T_target, 1, device=cost_matrix.device)

        # 计算传输矩阵
        transport_matrix = u * K * v.transpose(1, 2)

        # 重新归一化行和（确保精确满足行和约束）
        row_sums = transport_matrix.sum(dim=2, keepdim=True)
        transport_matrix = transport_matrix * a.unsqueeze(2) / (row_sums + self.epsilon)

        return transport_matrix

    def _relaxed_sinkhorn_log_domain(self, cost_matrix, a, b):
        """
        Relaxed版本的对数域Sinkhorn算法
        """
        batch_size, T_source, T_target = cost_matrix.shape

        log_a = torch.log(a + self.epsilon).unsqueeze(2)
        log_K = -cost_matrix / self.temperature

        log_u = torch.zeros(batch_size, T_source, 1, device=cost_matrix.device)

        # 只严格更新u（行和约束）
        for i in range(self.sinkhorn_iterations):
            # 更新 log_u
            log_sum_exp = torch.logsumexp(log_K, dim=2, keepdim=True)
            log_u = log_a - log_sum_exp

        # 不计算v，直接使用u
        log_transport = log_u + log_K
        transport_matrix = torch.exp(log_transport)

        # 确保行和精确
        row_sums = transport_matrix.sum(dim=2, keepdim=True)
        transport_matrix = transport_matrix * a.unsqueeze(2) / (row_sums + self.epsilon)

        return transport_matrix


class AdaptiveDiscriminativeOT(nn.Module):
    def __init__(self, feature_dim=None, normalize=True, iterations=10):
        super().__init__()
        self.feature_dim = feature_dim
        self.normalize = normalize
        self.iterations = iterations
        self.eps = 0.01
        self.register_buffer('prev_transport', None)

    def compute_innovative_cost(self, X_source, X_target):
        if self.normalize:
            X_source = F.normalize(X_source, p=2, dim=-1)
            X_target = F.normalize(X_target, p=2, dim=-1)

        # 基础代价矩阵 [B, N, M]
        sim_matrix = torch.bmm(X_source, X_target.transpose(1, 2))
        cost = 1.0 - sim_matrix

        # 创新点1：局部判别性偏置 (Local-Discrimination Bias)
        # 假设 AVIS 中相近位置的 Token 更倾向于匹配，通过构造一个相对位置先验来约束 Cost
        # 这种非线性变换让 OT 过程脱离了单纯的 Sinkhorn 相似度
        N, M = cost.shape[1], cost.shape[2]
        pos_bias = torch.abs(torch.arange(N).view(1, -1, 1) - torch.arange(M).view(1, 1, -1))
        pos_bias = pos_bias.to(cost.device).float() / max(N, M)
        cost = cost + 0.1 * pos_bias  # 鼓励局部匹配，减少全局误匹配

        return cost

    def sinkhorn(self, cost, eps, momentum=0.1):
        batch_size, n, m = cost.shape

        # 初始权重 (Uniform marginals)
        mu = torch.zeros(batch_size, n, device=cost.device)
        nu = torch.zeros(batch_size, m, device=cost.device)

        # 创新点2：引入前一时刻的传输计划作为先验 (无需额外参数)
        # 这能有效解决 AVIS 中的时间一致性问题
        K = -cost / eps
        if self.prev_transport is not None and self.prev_transport.shape == K.shape:
            K = K + momentum * torch.log(self.prev_transport + 1e-8)

        # Sinkhorn 迭代
        u, v = torch.zeros_like(mu), torch.zeros_like(nu)
        for _ in range(self.iterations):
            u = mu - torch.logsumexp(K + v.unsqueeze(1), dim=2)
            v = nu - torch.logsumexp(K + u.unsqueeze(2), dim=1)

        transport_matrix = torch.exp(K + u.unsqueeze(2) + v.unsqueeze(1))

        # 更新 Buffer 供下一帧使用 (detach 保证不影响梯度流)
        self.prev_transport = transport_matrix.detach()

        return transport_matrix

    def forward(self, X_source, X_target):
        # 1. 结合局部先验的 Cost 计算
        cost = self.compute_innovative_cost(X_source, X_target)

        # adaptive_eps = self.eps * (torch.std(X_source) / (torch.std(X_target) + 1e-6))

        transport_matrix = self.sinkhorn(cost, eps=self.eps)

        # 4. 特征对齐
        X_aligned = torch.bmm(transport_matrix.transpose(1, 2), X_source)

        return X_aligned