import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import math


class SemanticScanner(nn.Module):
    """
    高效的语义相似度驱动扫描模块
    专为Mask2Former的query序列设计，用于Mamba处理
    """

    def __init__(
            self,
            d_model: int,
            k_nearest: int = 8,
            temperature: float = 1.0,
            use_learnable_similarity: bool = True,
            cache_steps: int = 5
    ):
        """
        Args:
            d_model: query特征维度
            k_nearest: 每次选择最相似的k个候选（平衡效率和质量）
            temperature: Gumbel-Softmax温度参数
            use_learnable_similarity: 是否使用学习型相似度度量
            cache_steps: 相似度矩阵缓存步数
        """
        super().__init__()
        self.d_model = d_model
        self.k_nearest = k_nearest
        self.temperature = temperature
        self.cache_steps = cache_steps
        self.test_cache_steps = cache_steps
        self.cache_counter = 0
        self.test_cache_counter = 0
        self.is_test = False
        self.cached_similarity = None

        # 学习型相似度度量
        if use_learnable_similarity:
            self.similarity_proj = nn.Sequential(
                nn.Linear(d_model, d_model // 4),
                nn.ReLU(),
                nn.Linear(d_model // 4, d_model // 8),
                nn.ReLU(),
                nn.Linear(d_model // 8, 1)
            )
        else:
            self.similarity_proj = None

        # 位置编码补偿
        self.pos_compensation = nn.Parameter(torch.zeros(1, 1, d_model))

    def compute_similarity_matrix(self, queries: torch.Tensor) -> torch.Tensor:
        """
        计算语义相似度矩阵，支持缓存机制
        Args:
            queries: [B, L, D] query特征
        Returns:
            similarity_matrix: [B, L, L] 相似度矩阵
        """
        B, L, D = queries.shape

        # 检查缓存
        if (self.cached_similarity is not None and
                self.cache_counter < self.cache_steps and
                self.cached_similarity.shape == (B, L, L) and self.training):
            self.cache_counter += 1
            return self.cached_similarity

        if self.is_test==False and not self.training:
            self.reset_cache()
            self.is_test = True


        if (self.cached_similarity is not None and self.test_cache_counter < self.test_cache_steps and not self.training):
            self.test_cache_counter += 1
            test_similarity = self.cached_similarity
            if self.test_cache_counter == self.test_cache_steps:
                self.reset_cache()
                self.is_test = False
            return test_similarity

        # 特征归一化
        queries_norm = F.normalize(queries, p=2, dim=-1)

        if self.similarity_proj is not None:
            # 学习型相似度
            # 计算所有query对的特征差异
            q1 = queries_norm.unsqueeze(2)  # [B, L, 1, D]
            q2 = queries_norm.unsqueeze(1)  # [B, 1, L, D]
            diff = torch.abs(q1 - q2)  # [B, L, L, D]

            # 通过MLP计算相似度
            similarity = self.similarity_proj(diff).squeeze(-1)  # [B, L, L]
            similarity = torch.sigmoid(similarity)
        else:
            # 余弦相似度（更高效）
            similarity = torch.bmm(queries_norm, queries_norm.transpose(1, 2))
            similarity = (similarity + 1) / 2  # 归一化到[0,1]

        # 缓存结果
        self.cached_similarity = similarity.detach()
        self.cache_counter = 0

        return similarity

    def greedy_scanning_order(self, similarity_matrix: torch.Tensor) -> torch.Tensor:
        """
        基于贪心算法的高效扫描顺序生成
        Args:
            similarity_matrix: [B, L, L] 相似度矩阵
        Returns:
            scan_order: [B, L] 扫描顺序索引
        """
        B, L, _ = similarity_matrix.shape
        device = similarity_matrix.device

        scan_order = []

        for b in range(B):
            order = []
            visited = torch.zeros(L, dtype=torch.bool, device=device)

            # 选择起始点（选择与其他所有点平均相似度最高的点）
            avg_sim = similarity_matrix[b].mean(dim=1)
            current = torch.argmax(avg_sim).item()
            order.append(current)
            visited[current] = True

            # 贪心选择下一个最相似的未访问点
            for _ in range(L - 1):
                # 获取当前点与未访问点的相似度
                sim_to_current = similarity_matrix[b, current]
                sim_to_current[visited] = -1  # 已访问点设为最小值

                # 选择最相似的k个候选点中的随机一个（增加多样性）
                if L - len(order) <= self.k_nearest:
                    # 剩余点较少时直接选择最相似的
                    next_point = torch.argmax(sim_to_current).item()
                else:
                    # 从top-k中随机选择
                    _, top_k_indices = torch.topk(sim_to_current, self.k_nearest)
                    weights = F.softmax(sim_to_current[top_k_indices] / self.temperature, dim=0)
                    next_idx = torch.multinomial(weights, 1).item()
                    next_point = top_k_indices[next_idx].item()

                order.append(next_point)
                visited[next_point] = True
                current = next_point

            scan_order.append(order)

        return torch.tensor(scan_order, device=device)

    def apply_scanning_order(
            self,
            queries: torch.Tensor,
            scan_order: torch.Tensor
    ) -> torch.Tensor:
        """
        根据扫描顺序重新排列queries
        Args:
            queries: [B, L, D] 原始query序列
            scan_order: [B, L] 扫描顺序
        Returns:
            reordered_queries: [B, L, D] 重新排列的query序列
        """
        B, L, D = queries.shape

        # 使用gather操作高效重排
        scan_order_expanded = scan_order.unsqueeze(-1).expand(B, L, D)
        reordered_queries = torch.gather(queries, 1, scan_order_expanded)

        # 添加位置补偿（补偿因重排序造成的位置信息损失）
        pos_weight = torch.arange(L, device=queries.device).float() / L
        pos_weight = pos_weight.view(1, L, 1)
        reordered_queries = reordered_queries + self.pos_compensation * pos_weight

        return reordered_queries

    def forward(self, queries: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        Args:
            queries: [B, L, D] query特征
        Returns:
            reordered_queries: [B, L, D] 重新排列的query序列
            scan_order: [B, L] 扫描顺序（用于调试和可视化）
        """
        # 计算相似度矩阵
        similarity_matrix = self.compute_similarity_matrix(queries)

        # 生成扫描顺序
        scan_order = self.greedy_scanning_order(similarity_matrix)

        # 应用扫描顺序
        # reordered_queries = self.apply_scanning_order(queries, scan_order)

        return scan_order

    def reset_cache(self):
        """重置缓存（在验证或推理开始时调用）"""
        self.cached_similarity = None
        self.cache_counter = 0
        self.test_cache_counter = 0


class MambaWithSemanticScanning(nn.Module):
    """
    集成语义扫描的Mamba模块示例
    """

    def __init__(
            self,
            d_model: int,
            d_state: int = 16,
            d_conv: int = 4,
            expand: int = 2,
            **scanner_kwargs
    ):
        super().__init__()

        # 语义扫描器
        self.semantic_scanner = SemanticScanner(d_model, **scanner_kwargs)

        # 简化的Mamba块（实际使用时替换为真正的Mamba实现）
        self.d_inner = int(expand * d_model)
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            bias=True,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
        )
        self.act = nn.SiLU()
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

        # SSM参数（简化版本）
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1, dtype=torch.float32)))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.dt_proj = nn.Linear(self.d_inner, d_state, bias=True)
        self.B_proj = nn.Linear(self.d_inner, d_state, bias=False)
        self.C_proj = nn.Linear(self.d_inner, d_state, bias=False)

    def forward(self, x: torch.Tensor, use_scanning: bool = True) -> torch.Tensor:
        """
        Args:
            x: [B, L, D] 输入query序列
            use_scanning: 是否使用语义扫描
        Returns:
            output: [B, L, D] 处理后的序列
        """
        B, L, D = x.shape

        if use_scanning:
            # 应用语义扫描
            x_scanned, scan_order = self.semantic_scanner(x)
        else:
            x_scanned = x
            scan_order = None

        # Mamba处理（简化版本）
        # 投影到内部维度
        xz = self.in_proj(x_scanned)  # [B, L, 2*d_inner]
        x_inner, z = xz.chunk(2, dim=-1)  # 各自 [B, L, d_inner]

        # 1D卷积
        x_conv = self.conv1d(x_inner.transpose(1, 2))[..., :L].transpose(1, 2)
        x_conv = self.act(x_conv)

        # SSM处理（这里用简化的线性变换代替完整的SSM）
        y = x_conv * z  # 简化的门控

        # 输出投影
        output = self.out_proj(y)

        if use_scanning and scan_order is not None:
            # 恢复原始顺序
            original_order = torch.argsort(scan_order, dim=1)
            original_order_expanded = original_order.unsqueeze(-1).expand(B, L, D)
            output = torch.gather(output, 1, original_order_expanded)

        return output


# 使用示例和测试
if __name__ == "__main__":
    # 模拟Mask2Former的query输出
    B, L, D = 2, 100, 256  # batch_size=2, num_queries=100, feature_dim=256

    # 创建模型
    model = MambaWithSemanticScanning(
        d_model=D,
        k_nearest=8,
        temperature=0.8,
        use_learnable_similarity=True,
        cache_steps=5
    )

    # 模拟输入
    queries = torch.randn(B, L, D)

    # 前向传播
    print("输入shape:", queries.shape)

    # 带语义扫描的处理
    with torch.no_grad():
        output_with_scan = model(queries, use_scanning=True)
        print("带扫描输出shape:", output_with_scan.shape)

        # 不带扫描的处理（对比）
        output_without_scan = model(queries, use_scanning=False)
        print("不带扫描输出shape:", output_without_scan.shape)

    # 性能测试
    import time

    model.eval()
    warmup_steps = 10
    test_steps = 100

    # 预热
    for _ in range(warmup_steps):
        with torch.no_grad():
            _ = model(queries, use_scanning=True)

    # 测试带扫描的性能
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    start_time = time.time()

    for _ in range(test_steps):
        with torch.no_grad():
            _ = model(queries, use_scanning=True)

    torch.cuda.synchronize() if torch.cuda.is_available() else None
    scan_time = (time.time() - start_time) / test_steps

    # 测试不带扫描的性能
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    start_time = time.time()

    for _ in range(test_steps):
        with torch.no_grad():
            _ = model(queries, use_scanning=False)

    torch.cuda.synchronize() if torch.cuda.is_available() else None
    no_scan_time = (time.time() - start_time) / test_steps

    print(f"\n性能对比:")
    print(f"带语义扫描: {scan_time * 1000:.2f}ms")
    print(f"不带扫描: {no_scan_time * 1000:.2f}ms")
    print(f"开销比例: {scan_time / no_scan_time:.2f}x")

    # 参数量统计
    total_params = sum(p.numel() for p in model.parameters())
    scanner_params = sum(p.numel() for p in model.semantic_scanner.parameters())
    print(f"\n参数统计:")
    print(f"总参数量: {total_params:,}")
    print(f"扫描器参数量: {scanner_params:,}")
    print(f"扫描器参数占比: {scanner_params / total_params:.2%}")