import torch
import torch.nn as nn
import torch.nn.functional as F


class MMDGlobalAlignment(nn.Module):
    """
    Maximum Mean Discrepancy-based Global Cross-modal Alignment
    使用MMD测量两个模态分布之间的统计差异，实现分布级别的隐式对齐
    """

    def __init__(self, kernel_type='gaussian', sigma=None, multi_scale=True,
                 learnable_sigma=False):
        """
        Args:
            kernel_type: 核函数类型 ('gaussian', 'laplacian', 'multiscale')
            sigma: 核带宽参数。如果为None，将自动根据数据估计
            multi_scale: 是否使用多尺度核（多个sigma值）
            learnable_sigma: sigma是否可学习
        """
        super().__init__()
        self.kernel_type = kernel_type
        self.multi_scale = multi_scale

        if multi_scale:
            # 多尺度：使用多个固定的sigma值
            self.sigmas = [0.1, 1.0, 10.0]
        else:
            if sigma is None:
                sigma = 1.0  # 默认值

            if learnable_sigma:
                # 可学习的sigma参数
                self.sigma = nn.Parameter(torch.tensor(sigma, dtype=torch.float32))
            else:
                # 固定的sigma参数
                self.register_buffer('sigma', torch.tensor(sigma, dtype=torch.float32))

    def compute_pairwise_distance(self, X, Y=None):
        """
        计算成对的欧氏距离平方
        Args:
            X: [batch_size, T_x, d] 特征序列
            Y: [batch_size, T_y, d] 特征序列（如果为None，则计算X内部的距离）
        Returns:
            dist: [batch_size, T_x, T_y] 或 [batch_size, T_x, T_x] 距离矩阵
        """
        if Y is None:
            Y = X

        # 计算 ||X||² - [batch_size, T_x, 1]
        X_norm = (X ** 2).sum(dim=-1, keepdim=True)

        # 计算 ||Y||² - [batch_size, 1, T_y]
        Y_norm = (Y ** 2).sum(dim=-1, keepdim=True).transpose(1, 2)

        # 计算 X·Y^T - [batch_size, T_x, T_y]
        XY = torch.bmm(X, Y.transpose(1, 2))

        # ||X - Y||² = ||X||² + ||Y||² - 2X·Y^T
        dist = X_norm + Y_norm - 2.0 * XY

        # 数值稳定性：确保非负
        dist = torch.clamp(dist, min=0.0)

        return dist

    def gaussian_kernel(self, dist, sigma):
        """
        高斯核函数（公式9）
        k(x, y) = exp(-||x - y||²₂ / (2σ²))
        Args:
            dist: [batch_size, T_x, T_y] 距离平方矩阵
            sigma: 标量或张量，核带宽参数
        Returns:
            kernel: [batch_size, T_x, T_y] 核矩阵
        """
        # 计算 -dist / (2σ²)
        gamma = 1.0 / (2.0 * sigma ** 2)
        kernel = torch.exp(-gamma * dist)
        return kernel

    def laplacian_kernel(self, dist, sigma):
        """
        拉普拉斯核函数（可选的核函数）
        k(x, y) = exp(-||x - y||₂ / σ)
        Args:
            dist: [batch_size, T_x, T_y] 距离平方矩阵
            sigma: 核带宽参数
        Returns:
            kernel: [batch_size, T_x, T_y] 核矩阵
        """
        # 先对距离平方取平方根得到欧氏距离
        euclidean_dist = torch.sqrt(dist + 1e-12)  # 加小量防止梯度问题
        kernel = torch.exp(-euclidean_dist / sigma)
        return kernel

    def compute_kernel_matrix(self, dist, sigma=None):
        """
        根据kernel_type计算核矩阵
        Args:
            dist: [batch_size, T_x, T_y] 距离矩阵
            sigma: 核带宽（如果为None，使用self.sigma）
        Returns:
            kernel: [batch_size, T_x, T_y] 核矩阵
        """
        if sigma is None:
            sigma = self.sigma

        if self.kernel_type == 'gaussian':
            return self.gaussian_kernel(dist, sigma)
        elif self.kernel_type == 'laplacian':
            return self.laplacian_kernel(dist, sigma)
        else:
            raise ValueError(f"Unknown kernel type: {self.kernel_type}")

    def estimate_sigma(self, X, Y):
        """
        基于数据自适应估计sigma（使用中位数启发式）
        Args:
            X: [batch_size, T_x, d]
            Y: [batch_size, T_y, d]
        Returns:
            sigma: 估计的带宽参数
        """
        with torch.no_grad():
            # 计算跨模态距离
            dist_xy = self.compute_pairwise_distance(X, Y)
            # 使用中位数作为sigma的估计
            median_dist = torch.median(dist_xy)
            sigma = torch.sqrt(median_dist / 2.0)
            # 避免sigma过小
            sigma = torch.clamp(sigma, min=0.1)
        return sigma

    def compute_mmd_squared(self, X, Y, sigma=None):
        """
        计算MMD²损失（公式8）
        MMD²(X, Y) = 1/T_x² ΣΣ k(xi, xi') + 1/T_y² ΣΣ k(yj, yj') - 2/(T_x*T_y) ΣΣ k(xi, yj)

        Args:
            X: [batch_size, T_x, d] 源模态特征
            Y: [batch_size, T_y, d] 目标模态特征
            sigma: 核带宽（如果为None，使用self.sigma或自动估计）
        Returns:
            mmd_squared: [batch_size] 每个样本的MMD²值
        """
        batch_size, T_x, d = X.shape
        _, T_y, _ = Y.shape

        # 如果sigma未指定且设置为自适应，则估计sigma
        if sigma is None and not hasattr(self, 'sigma'):
            sigma = self.estimate_sigma(X, Y)
        elif sigma is None:
            sigma = self.sigma

        # 1. 计算 k(X, X) - 源模态内部核矩阵
        dist_xx = self.compute_pairwise_distance(X, X)
        K_xx = self.compute_kernel_matrix(dist_xx, sigma)

        # 2. 计算 k(Y, Y) - 目标模态内部核矩阵
        dist_yy = self.compute_pairwise_distance(Y, Y)
        K_yy = self.compute_kernel_matrix(dist_yy, sigma)

        # 3. 计算 k(X, Y) - 跨模态核矩阵
        dist_xy = self.compute_pairwise_distance(X, Y)
        K_xy = self.compute_kernel_matrix(dist_xy, sigma)

        # 计算三项的均值
        # 第一项：1/T_x² * sum(K_xx)
        term1 = K_xx.sum(dim=[1, 2]) / (T_x ** 2)

        # 第二项：1/T_y² * sum(K_yy)
        term2 = K_yy.sum(dim=[1, 2]) / (T_y ** 2)

        # 第三项：-2/(T_x*T_y) * sum(K_xy)
        term3 = -2.0 * K_xy.sum(dim=[1, 2]) / (T_x * T_y)

        # MMD² = term1 + term2 + term3
        mmd_squared = term1 + term2 + term3

        # 理论上MMD²应该非负，但数值误差可能导致略微为负
        mmd_squared = torch.clamp(mmd_squared, min=0.0)

        return mmd_squared

    def compute_multiscale_mmd(self, X, Y):
        """
        使用多个sigma值计算多尺度MMD（更鲁棒）
        Args:
            X: [batch_size, T_x, d]
            Y: [batch_size, T_y, d]
        Returns:
            mmd_squared: [batch_size] 多尺度MMD²的平均值
        """
        mmd_values = []
        for sigma in self.sigmas:
            mmd = self.compute_mmd_squared(X, Y, sigma=sigma)
            mmd_values.append(mmd)

        # 对多个尺度的MMD取平均
        mmd_squared = torch.stack(mmd_values, dim=0).mean(dim=0)
        return mmd_squared

    def forward(self, X_source, X_target, return_detailed=False):
        """
        计算两个模态之间的MMD损失
        Args:
            X_source: [batch_size, T_source, d] 源模态特征（如对齐后的视频/音频）
            X_target: [batch_size, T_target, d] 目标模态特征（如语言）
            return_detailed: 是否返回详细信息（用于调试/分析）
        Returns:
            loss: 标量，MMD²损失（对batch取平均）
            如果return_detailed=True，还返回：
                - mmd_per_sample: [batch_size] 每个样本的MMD²
                - sigma_used: 使用的sigma值
        """
        loss = torch.tensor(0.)
        for i in range(X_source.shape[0]):
            if self.multi_scale:
                mmd_per_sample = self.compute_multiscale_mmd(X_source[i], X_target[i])
                sigma_used = self.sigmas
            else:
                mmd_per_sample = self.compute_mmd_squared(X_source[i], X_target[i])
                sigma_used = self.sigma if hasattr(self, 'sigma') else None

            # 对batch取平均得到最终损失
            loss = loss+mmd_per_sample.mean()
        loss = loss/X_source.shape[0]
        if return_detailed:
            return loss, {
                'mmd_per_sample': mmd_per_sample,
                'sigma_used': sigma_used,
                'mean_mmd': loss.item()
            }
        else:
            return loss


# ============= 使用示例 =============
if __name__ == "__main__":
    # 设置随机种子
    torch.manual_seed(42)

    # 创建模拟数据
    batch_size = 4
    T_source = 20  # 源模态序列长度（如视频）
    T_target = 15  # 目标模态序列长度（如语言）
    d = 256  # 特征维度

    # 源模态和目标模态特征（这里是对齐后的特征）
    X_source = torch.randn(batch_size, T_source, d)
    X_target = torch.randn(batch_size, T_target, d)

    print("=" * 60)
    print("测试1: 基本的高斯核MMD")
    print("=" * 60)

    # 初始化MMD模块（固定sigma）
    mmd_module = MMDGlobalAlignment(
        kernel_type='gaussian',
        sigma=1.0,
        multi_scale=False,
        learnable_sigma=False
    )

    # 计算MMD损失
    loss = mmd_module(X_source, X_target)
    print(f"MMD² Loss: {loss.item():.6f}")

    # 获取详细信息
    loss, details = mmd_module(X_source, X_target, return_detailed=True)
    print(f"\n每个样本的MMD²: {details['mmd_per_sample']}")
    print(f"使用的sigma: {details['sigma_used']}")

    print("\n" + "=" * 60)
    print("测试2: 可学习的sigma")
    print("=" * 60)

    mmd_learnable = MMDGlobalAlignment(
        kernel_type='gaussian',
        sigma=1.0,
        learnable_sigma=True
    )

    print(f"初始sigma: {mmd_learnable.sigma.item():.4f}")

    # 模拟训练步骤
    optimizer = torch.optim.Adam(mmd_learnable.parameters(), lr=0.01)

    for step in range(3):
        optimizer.zero_grad()
        loss = mmd_learnable(X_source, X_target)
        loss.backward()
        optimizer.step()
        print(f"Step {step + 1}: Loss={loss.item():.6f}, Sigma={mmd_learnable.sigma.item():.4f}")

    print("\n" + "=" * 60)
    print("测试3: 多尺度MMD")
    print("=" * 60)

    mmd_multiscale = MMDGlobalAlignment(
        kernel_type='gaussian',
        multi_scale=True
    )

    loss, details = mmd_multiscale(X_source, X_target, return_detailed=True)
    print(f"多尺度MMD² Loss: {loss.item():.6f}")
    print(f"使用的sigmas: {details['sigma_used']}")

    print("\n" + "=" * 60)
    print("测试4: 拉普拉斯核")
    print("=" * 60)

    mmd_laplacian = MMDGlobalAlignment(
        kernel_type='laplacian',
        sigma=1.0
    )

    loss = mmd_laplacian(X_source, X_target)
    print(f"拉普拉斯核MMD² Loss: {loss.item():.6f}")

    print("\n" + "=" * 60)
    print("测试5: 验证MMD性质")
    print("=" * 60)

    # MMD(X, X) 应该接近0
    loss_same = mmd_module(X_source, X_source)
    print(f"MMD²(X, X) = {loss_same.item():.8f} (应该接近0)")

    # MMD(X, Y) 应该等于 MMD(Y, X)（对称性）
    loss_xy = mmd_module(X_source, X_target)
    loss_yx = mmd_module(X_target, X_source)
    print(f"MMD²(X, Y) = {loss_xy.item():.6f}")
    print(f"MMD²(Y, X) = {loss_yx.item():.6f}")
    print(f"差异: {abs(loss_xy.item() - loss_yx.item()):.8f} (应该接近0)")

    # 测试与非常不同的分布
    X_different = torch.randn(batch_size, T_source, d) * 5 + 10  # 不同的分布
    loss_diff = mmd_module(X_source, X_different)
    print(f"\nMMD²(X, X') where X' is very different = {loss_diff.item():.6f}")
    print(f"(应该明显大于 MMD²(X, Y) = {loss_xy.item():.6f})")

    print("\n" + "=" * 60)
    print("测试6: 梯度检查")
    print("=" * 60)

    # 确保梯度正常传播
    X_source_grad = torch.randn(batch_size, T_source, d, requires_grad=True)
    X_target_grad = torch.randn(batch_size, T_target, d, requires_grad=True)

    loss = mmd_module(X_source_grad, X_target_grad)
    loss.backward()

    print(f"X_source梯度范数: {X_source_grad.grad.norm().item():.6f}")
    print(f"X_target梯度范数: {X_target_grad.grad.norm().item():.6f}")
    print("✓ 梯度计算正常")