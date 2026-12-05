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
            temperature=0.1,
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

    def compute_cost_matrix(self, X_source, X_target):
        """
        计算成本矩阵（改进版）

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

        # 计算余弦相似度：[batch_size, T_source, T_target]
        cosine_similarity = torch.bmm(X_source, X_target.transpose(1, 2))

        # 转换为余弦距离
        cost_matrix = 1.0 - cosine_similarity

        # 由于归一化后余弦距离已经在[0,2]范围内，不需要额外clamp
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

        # 步骤3：应用传输矩阵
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


class TrimodalSinkhornOTAlignment(nn.Module):
    """
    三模态Sinkhorn OT对齐模块
    将音频和视频都对齐到语言模态
    """

    def __init__(
            self,
            feature_dim=None,
            normalize=True,
            sinkhorn_iterations=10,
            temperature=0.1,
            use_relaxed=True
    ):
        """
        Args:
            feature_dim: 特征维度
            normalize: 是否归一化
            sinkhorn_iterations: Sinkhorn迭代次数
            temperature: 温度系数
            use_relaxed: 是否使用relaxed版本
        """
        super().__init__()

        # 选择使用标准Sinkhorn或Relaxed Sinkhorn
        ot_class = RelaxedSinkhornOTAlignment if use_relaxed else SinkhornOTAlignment

        # 视频到语言的OT对齐
        self.ot_v2l = ot_class(
            feature_dim=feature_dim,
            normalize=normalize,
            sinkhorn_iterations=sinkhorn_iterations,
            temperature=temperature
        )

        # 音频到语言的OT对齐
        self.ot_a2l = ot_class(
            feature_dim=feature_dim,
            normalize=normalize,
            sinkhorn_iterations=sinkhorn_iterations,
            temperature=temperature
        )

    def forward(self, X_audio, X_video, X_language, return_transport_matrices=False):
        """
        三模态对齐

        Args:
            X_audio: [batch_size, T_audio, d] 音频特征
            X_video: [batch_size, T_video, d] 视频特征
            X_language: [batch_size, T_language, d] 语言特征
            return_transport_matrices: 是否返回传输矩阵

        Returns:
            X_audio_aligned: [batch_size, T_language, d] 对齐后的音频
            X_video_aligned: [batch_size, T_language, d] 对齐后的视频
            X_language: [batch_size, T_language, d] 原始语言特征
            (可选) transport_matrices: (M_a2l, M_v2l)
        """
        # 视频对齐到语言
        if return_transport_matrices:
            X_video_aligned, M_v2l = self.ot_v2l(
                X_video, X_language, return_transport_matrix=True
            )
        else:
            X_video_aligned = self.ot_v2l(X_video, X_language)

        # 音频对齐到语言
        if return_transport_matrices:
            X_audio_aligned, M_a2l = self.ot_a2l(
                X_audio, X_language, return_transport_matrix=True
            )
        else:
            X_audio_aligned = self.ot_a2l(X_audio, X_language)

        if return_transport_matrices:
            return X_audio_aligned, X_video_aligned, X_language, (M_a2l, M_v2l)
        else:
            return X_audio_aligned, X_video_aligned, X_language


def test_sinkhorn_ot_alignment():
    """测试Sinkhorn OT对齐模块"""
    print("=" * 80)
    print("测试 Sinkhorn-based OT Alignment")
    print("=" * 80)

    # 设置参数
    batch_size = 2
    T_audio = 50
    T_video = 30
    T_language = 20
    feature_dim = 128

    # 创建模拟数据
    X_audio = torch.randn(batch_size, T_audio, feature_dim)
    X_video = torch.randn(batch_size, T_video, feature_dim)
    X_language = torch.randn(batch_size, T_language, feature_dim)

    print(f"\n输入特征尺寸:")
    print(f"  音频: {X_audio.shape}")
    print(f"  视频: {X_video.shape}")
    print(f"  语言: {X_language.shape}")

    # 测试1：标准Sinkhorn对齐
    print("\n" + "-" * 80)
    print("测试1: 标准Sinkhorn OT对齐 (视频->语言)")
    print("-" * 80)

    sinkhorn_ot = SinkhornOTAlignment(
        feature_dim=feature_dim,
        normalize=True,
        sinkhorn_iterations=10,
        temperature=0.1,
        use_log_domain=True
    )

    X_video_aligned, M_v2l = sinkhorn_ot(
        X_video, X_language, return_transport_matrix=True
    )

    print(f"\n对齐后的视频特征: {X_video_aligned.shape}")
    print(f"传输矩阵形状: {M_v2l.shape}")

    # 验证传输矩阵的约束条件
    row_sums = M_v2l.sum(dim=2)  # [batch_size, T_video]
    col_sums = M_v2l.sum(dim=1)  # [batch_size, T_language]

    print(f"\n传输矩阵约束验证:")
    print(f"  行和 (应该约等于 {1.0 / T_video:.4f}):")
    print(f"    均值: {row_sums.mean().item():.6f}")
    print(f"    标准差: {row_sums.std().item():.6f}")
    print(f"  列和 (标准Sinkhorn应约等于 {1.0 / T_language:.4f}):")
    print(f"    均值: {col_sums.mean().item():.6f}")
    print(f"    标准差: {col_sums.std().item():.6f}")

    # 测试2：Relaxed Sinkhorn对齐
    print("\n" + "-" * 80)
    print("测试2: Relaxed Sinkhorn OT对齐 (视频->语言)")
    print("-" * 80)

    relaxed_ot = RelaxedSinkhornOTAlignment(
        feature_dim=feature_dim,
        normalize=True,
        sinkhorn_iterations=10,
        temperature=0.1
    )

    X_video_aligned_relaxed, M_v2l_relaxed = relaxed_ot(
        X_video, X_language, return_transport_matrix=True
    )

    row_sums_relaxed = M_v2l_relaxed.sum(dim=2)
    col_sums_relaxed = M_v2l_relaxed.sum(dim=1)

    print(f"\n传输矩阵约束验证 (Relaxed版本):")
    print(f"  行和 (应该约等于 {1.0 / T_video:.4f}):")
    print(f"    均值: {row_sums_relaxed.mean().item():.6f}")
    print(f"    标准差: {row_sums_relaxed.std().item():.6f}")
    print(f"  列和 (Relaxed版本允许不均匀):")
    print(f"    均值: {col_sums_relaxed.mean().item():.6f}")
    print(f"    标准差: {col_sums_relaxed.std().item():.6f}")
    print(f"    最小值: {col_sums_relaxed.min().item():.6f}")
    print(f"    最大值: {col_sums_relaxed.max().item():.6f}")

    # 测试3：三模态对齐
    print("\n" + "-" * 80)
    print("测试3: 三模态Sinkhorn OT对齐")
    print("-" * 80)

    trimodal_ot = TrimodalSinkhornOTAlignment(
        feature_dim=feature_dim,
        normalize=True,
        sinkhorn_iterations=10,
        temperature=0.1,
        use_relaxed=True
    )

    X_a_aligned, X_v_aligned, X_l, (M_a2l, M_v2l) = trimodal_ot(
        X_audio, X_video, X_language, return_transport_matrices=True
    )

    print(f"\n对齐后的特征尺寸:")
    print(f"  音频对齐: {X_a_aligned.shape}")
    print(f"  视频对齐: {X_v_aligned.shape}")
    print(f"  语言原始: {X_l.shape}")
    print(f"\n✓ 所有模态都对齐到语言序列长度 T_language={T_language}")

    # 测试4：可视化传输矩阵的软对齐特性
    print("\n" + "-" * 80)
    print("测试4: 传输矩阵软对齐可视化 (batch 0, 前5个源token)")
    print("-" * 80)

    M_example = M_v2l_relaxed[0, :5, :].cpu().numpy()
    print("\n视频token -> 语言token 软对齐分布:")
    for i in range(5):
        # 找到权重最大的前3个目标token
        top3_indices = M_example[i].argsort()[-3:][::-1]
        top3_weights = M_example[i][top3_indices]

        print(f"  视频token {i:2d}:")
        for idx, weight in zip(top3_indices, top3_weights):
            if weight > 0.01:  # 只显示权重>1%的对齐
                print(f"    -> 语言token {idx:2d}: {weight:.4f}")

    # 测试5：比较不同温度的影响
    print("\n" + "-" * 80)
    print("测试5: 温度参数对软对齐的影响")
    print("-" * 80)

    temperatures = [0.01, 0.1, 1.0]
    for temp in temperatures:
        ot_temp = SinkhornOTAlignment(
            feature_dim=feature_dim,
            temperature=temp,
            sinkhorn_iterations=10
        )
        _, M_temp = ot_temp(X_video[:1], X_language[:1], return_transport_matrix=True)

        # 计算传输矩阵的稀疏度（非零元素的有效数量）
        M_flat = M_temp[0].flatten()
        entropy = -(M_flat * torch.log(M_flat + 1e-10)).sum()

        print(f"\n  温度 λ = {temp:.2f}:")
        print(f"    矩阵熵: {entropy.item():.4f} (越大越均匀)")
        print(f"    最大值: {M_temp.max().item():.4f}")
        print(f"    有效非零值比例: {(M_temp > 0.01).float().mean().item():.2%}")

    print("\n" + "=" * 80)
    print("测试完成！")
    print("=" * 80)

    # 额外测试：梯度反向传播
    print("\n" + "-" * 80)
    print("测试6: 梯度反向传播")
    print("-" * 80)

    X_video_grad = X_video.clone().requires_grad_(True)
    X_language_grad = X_language.clone().requires_grad_(True)

    ot_grad = SinkhornOTAlignment(feature_dim=feature_dim)
    X_aligned_grad = ot_grad(X_video_grad, X_language_grad)

    # 计算一个简单的损失
    loss = X_aligned_grad.sum()
    loss.backward()

    print(f"✓ 梯度反向传播成功")
    print(f"  X_video梯度范数: {X_video_grad.grad.norm().item():.6f}")
    print(f"  X_language梯度范数: {X_language_grad.grad.norm().item():.6f}")


if __name__ == "__main__":
    test_sinkhorn_ot_alignment()