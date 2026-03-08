"""
LIF 神经元 + SDSA 算子 + Adding Problem 压力测试
参考: Spike-Driven Transformer (Yao et al., 2023) / V2 (Yao et al., 2024)

完全抛弃图像相关操作，适配 1-D 序列任务。
Python 3.12.6
"""
from __future__ import annotations
import math
import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# ═══════════════════════════════════════════════════════════════════════════════
# 1. 替代梯度 (Surrogate Gradient)
# ═══════════════════════════════════════════════════════════════════════════════

@torch.jit.script
def _lif_scan_jit(x: torch.Tensor, beta: float, threshold: float) -> tuple[torch.Tensor, torch.Tensor]:
    """
    JIT 编译的 LIF 时间扫描（无 Python 循环开销）。
    返回 (spikes, deltas)，其中 deltas = U[t] - threshold 供反向传播使用。
    """
    T = x.shape[0]
    spikes = torch.empty_like(x)
    deltas = torch.empty_like(x)
    H = torch.zeros_like(x[0])
    for t in range(T):
        U = H + x[t]
        S = (U >= threshold).to(x.dtype)
        H = beta * U * (1.0 - S)
        spikes[t] = S
        deltas[t] = U - threshold
    return spikes, deltas


class _LIFScan(torch.autograd.Function):
    """
    将整个 T 步 LIF 时间扫描封装为 **单个** autograd 节点。

    优势：原实现每步调用一次 spike_fn，T 步循环在计算图中产生 T 个节点；
    此版本整个序列只产生 1 个节点，反向传播开销降低至 O(1) 图遍历。
    前向使用 JIT 编译版本，消除 Python 循环开销。
    """
    @staticmethod
    def forward(ctx: torch.autograd.function.FunctionCtx,
                x: torch.Tensor,
                beta: float,
                threshold: float,
                alpha: float) -> torch.Tensor:
        spikes, deltas = _lif_scan_jit(x, beta, threshold)
        ctx.save_for_backward(deltas)
        ctx.alpha = alpha
        return spikes

    @staticmethod
    def backward(ctx: torch.autograd.function.FunctionCtx,
                 grad_out: torch.Tensor):
        (deltas,) = ctx.saved_tensors
        alpha = ctx.alpha
        # ATan 替代梯度（向量化，一次运算覆盖所有 T 步）
        sg = alpha / (2.0 * (1.0 + (alpha * math.pi / 2.0 * deltas).pow(2)))
        return grad_out * sg, None, None, None


def spike_fn(x: torch.Tensor,
             threshold: float = 1.0,
             alpha: float = 2.0) -> torch.Tensor:
    """单步 ATan 替代梯度脉冲发放（供外部直接调用）。"""
    class _Step(torch.autograd.Function):
        @staticmethod
        def forward(ctx, u):
            ctx.save_for_backward(u - threshold)
            ctx.alpha = alpha
            return (u >= threshold).to(u.dtype)
        @staticmethod
        def backward(ctx, g):
            (d,) = ctx.saved_tensors
            sg = alpha / (2.0 * (1.0 + (alpha * math.pi / 2.0 * d).pow(2)))
            return g * sg
    return _Step.apply(x)


# ═══════════════════════════════════════════════════════════════════════════════
# 2. LIF 神经元 (Leaky Integrate-and-Fire)
# ═══════════════════════════════════════════════════════════════════════════════

class LIFNeuron(nn.Module):
    """
    多步 LIF 神经元（Multi-step LIF）。

    状态方程（参考论文公式 4-6）：
        U[t]  = H[t-1] + X[t]            # 充电
        S[t]  = Θ(U[t] - u_th)           # 脉冲发放
        H[t]  = β · U[t] · (1 - S[t])   # 硬重置后的膜电位 (V_reset=0)

    其中 β = 1 - 1/τ 为泄漏系数。

    参数
    ----
    tau       : 时间常数 τ，控制泄漏速率
    threshold : 发放阈值 u_th
    alpha     : ATan 替代梯度的尖锐度参数
    """

    def __init__(self,
                 tau: float = 2.0,
                 threshold: float = 1.0,
                 alpha: float = 2.0) -> None:
        super().__init__()
        self.tau = tau
        self.threshold = threshold
        self.alpha = alpha

    @property
    def beta(self) -> float:
        """泄漏系数 β = 1 - 1/τ"""
        return 1.0 - 1.0 / self.tau

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        参数
        ----
        x : 形状 (T, B, ...) — 第 0 维为时间步 T

        返回
        ----
        spikes : 同形状的二值 {0,1} 脉冲张量

        实现
        ----
        整个 T 步扫描封装为单个 autograd 节点（_LIFScan），
        相比逐步调用 spike_fn 可将计算图节点数从 T 个降为 1 个。
        """
        return _LIFScan.apply(x, self.beta, self.threshold, self.alpha)

    def extra_repr(self) -> str:
        return f"tau={self.tau}, threshold={self.threshold}, beta={self.beta:.4f}"


# ═══════════════════════════════════════════════════════════════════════════════
# 3. SDSA — Spike-Driven Self-Attention（序列版本）
# ═══════════════════════════════════════════════════════════════════════════════

class SDSA(nn.Module):
    """
    脉冲驱动自注意力（Spike-Driven Self-Attention），适配 1-D 令牌序列。

    输入  : (T, B, N, D)  — T 时间步, B 批次, N 序列长度, D 嵌入维度
    输出  : (T, B, N, D)  — 同形状（连续膜电位，非脉冲）

    SDSA-1 — 线性复杂度 O(N·D):
        Q_s, K_s, V_s ∈ {0,1}^(T,B,N,D)  （均为二值脉冲）
        KV   = Σ_{n=1}^{N}  K_s[n] ⊙ V_s[n]   →  (T, B, 1, D)
        KV_s = SN(KV)                            →  二值化聚合向量
        out  = Q_s ⊙ KV_s                        →  (T, B, N, D)  广播

    不含 Softmax，不含尺度因子乘法（保持脉冲驱动范式）。

    速度优化：
    - 用 LayerNorm 代替 BatchNorm1d，避免 (T*B*N, D) 大型 reshape
    - 将 Q/K/V 投影融合为单次 nn.Linear(dim, 3*dim) 调用，减少 kernel 启动次数

    参考文献
    --------
    Yao et al. (2023). Spike-Driven Transformer. NeurIPS.
    公式 (9) / 图 1(b) SDSA Version 1
    """

    def __init__(self,
                 dim: int,
                 num_heads: int = 4,
                 tau: float = 2.0) -> None:
        super().__init__()
        assert dim % num_heads == 0, \
            f"dim={dim} 必须能被 num_heads={num_heads} 整除"
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        # ── 融合 QKV 投影: 单次 Linear(D→3D) 代替三次独立的 Linear(D→D) ──
        # LayerNorm 直接作用于最后一维，无需任何 reshape
        self.qkv_proj = nn.Linear(dim, 3 * dim, bias=False)
        self.q_ln  = nn.LayerNorm(dim)
        self.k_ln  = nn.LayerNorm(dim)
        self.v_ln  = nn.LayerNorm(dim)
        self.q_lif = LIFNeuron(tau=tau)
        self.k_lif = LIFNeuron(tau=tau)
        self.v_lif = LIFNeuron(tau=tau)

        # ── KV 聚合后的脉冲层（阈值 0.5 提升稀疏性）──────────────────────────
        self.attn_lif = LIFNeuron(tau=tau, threshold=0.5)

        # ── 输出投影: LayerNorm 无需 reshape ──────────────────────────────
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.out_ln   = nn.LayerNorm(dim)

    def forward(self, spikes: torch.Tensor) -> torch.Tensor:
        """
        参数
        ----
        spikes : (T, B, N, D) — 由 SpikeBlock 中的 shortcut_lif 产生的脉冲

        返回
        ----
        out : (T, B, N, D) — 连续输出（膜电位级别，非脉冲）
        """
        T, B, N, D = spikes.shape
        nh = self.num_heads
        hd = self.head_dim

        # 单次矩阵乘法产生 QKV，再沿最后维切分 → 各 (T, B, N, D)
        qkv = self.qkv_proj(spikes)                # (T, B, N, 3D)
        q, k, v = qkv.chunk(3, dim=-1)             # 各 (T, B, N, D)

        # LayerNorm（直接作用于最后维，无需 reshape）+ LIF 脉冲发放 → {0,1}
        Q = self.q_lif(self.q_ln(q))               # (T, B, N, D)
        K = self.k_lif(self.k_ln(k))
        V = self.v_lif(self.v_ln(v))

        # 多头拆分: (T, B, N, D) → (T, B, N, nh, hd)
        Q = Q.reshape(T, B, N, nh, hd)
        K = K.reshape(T, B, N, nh, hd)
        V = V.reshape(T, B, N, nh, hd)

        # SDSA-1: KV = Σ_n K[n]⊙V[n] → (T, B, 1, nh, hd)
        KV = (K * V).sum(dim=2, keepdim=True)      # 沿 N 维求和
        KV = self.attn_lif(KV)                     # 二值化稀疏脉冲

        # 掩码: Q ⊙ KV（N 维广播）→ (T, B, N, D)
        out = (Q * KV).reshape(T, B, N, D)

        # 输出投影: LayerNorm 直接作用于最后维
        out = self.out_ln(self.out_proj(out))       # (T, B, N, D)
        return out


# ═══════════════════════════════════════════════════════════════════════════════
# 4. Spike MLP
# ═══════════════════════════════════════════════════════════════════════════════

class SpikeMLP(nn.Module):
    """
    两层脉冲 MLP（对应论文 MS_MLP_Conv 的序列版本）。

    流程（膜电位残差连接）:
        identity = x
        h  = ln1( fc1(lif1(x)) )   // 发放 → 投影 → LayerNorm
        h  = ln2( fc2(lif2(h)) )   // 发放 → 投影 → LayerNorm
        return h + identity        // 膜电位残差

    优化：LayerNorm 直接作用于最后维度，无需 (T*B*N, D) 大型 reshape。
    """

    def __init__(self,
                 dim: int,
                 hidden_dim: int,
                 tau: float = 2.0) -> None:
        super().__init__()
        self.lif1 = LIFNeuron(tau=tau)
        self.fc1  = nn.Linear(dim, hidden_dim, bias=False)
        self.ln1  = nn.LayerNorm(hidden_dim)

        self.lif2 = LIFNeuron(tau=tau)
        self.fc2  = nn.Linear(hidden_dim, dim, bias=False)
        self.ln2  = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x : (T, B, N, D) 膜电位"""
        identity = x

        # 第一层：LIF → Linear → LayerNorm（直接在 (T,B,N,HD) 上操作，无需 reshape）
        h = self.ln1(self.fc1(self.lif1(x)))   # (T, B, N, HD)

        # 第二层：LIF → Linear → LayerNorm
        h = self.ln2(self.fc2(self.lif2(h)))   # (T, B, N, D)

        return h + identity                    # 膜电位残差


# ═══════════════════════════════════════════════════════════════════════════════
# 5. Spike-Driven Transformer Block
# ═══════════════════════════════════════════════════════════════════════════════

class SpikeBlock(nn.Module):
    """
    脉冲驱动 Transformer 编码器块。

    膜电位残差连接 (Membrane Shortcut, MS):
        x = x + SDSA( shortcut_lif(x) )   // 先发放再注意力
        x = x + SpikeMLP(x)               // MLP 内部有自己的残差

    这种设计保证残差流为全精度膜电位，而块内运算全为稀疏脉冲。
    """

    def __init__(self,
                 dim: int,
                 num_heads: int = 4,
                 mlp_ratio: float = 4.0,
                 tau: float = 2.0) -> None:
        super().__init__()
        # 膜电位快捷路径上的 LIF（在送入注意力前发放）
        self.shortcut_lif = LIFNeuron(tau=tau)
        self.attn = SDSA(dim, num_heads=num_heads, tau=tau)
        self.mlp  = SpikeMLP(dim, int(dim * mlp_ratio), tau=tau)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x : (T, B, N, D) 膜电位"""
        # 注意力分支：发放脉冲 → SDSA → 加回膜电位
        x = x + self.attn(self.shortcut_lif(x))
        # MLP 分支（内含膜电位残差）
        x = x + self.mlp(x)
        return x


# ═══════════════════════════════════════════════════════════════════════════════
# 6. 完整模型 — SpikeFormer for Adding Problem
# ═══════════════════════════════════════════════════════════════════════════════

class SpikeFormerAdding(nn.Module):
    """
    用于 Adding Problem 的 Spike-Driven Transformer。

    输入  : (B, N, 2)  — N 个时间位置，每个位置含 [值, 标志位]
    输出  : (B,)       — 标量预测（对应两个标记位置值的和）

    SNN 时间步 T：将静态序列复制 T 份输入 SNN（与图像分类任务相同做法）。
    T 轮仿真后对时间步取均值，再对令牌取均值，最终线性头回归。
    """

    def __init__(self,
                 seq_len: int,
                 dim: int = 64,
                 num_heads: int = 4,
                 depth: int = 2,
                 mlp_ratio: float = 4.0,
                 T: int = 4,
                 tau: float = 2.0) -> None:
        super().__init__()
        self.T = T

        # 输入嵌入：(B, N, 2) → (B, N, D)
        self.input_proj = nn.Linear(2, dim)

        # 可学习位置编码
        self.pos_embed = nn.Parameter(torch.zeros(1, seq_len, dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # Spike-Driven Transformer 编码器层堆叠
        self.blocks = nn.ModuleList([
            SpikeBlock(dim,
                       num_heads=num_heads,
                       mlp_ratio=mlp_ratio,
                       tau=tau)
            for _ in range(depth)
        ])

        # 分类/回归头：全局平均池化 → Linear
        self.head = nn.Linear(dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (B, N, 2)
        返回: (B,) 预测的两标记值之和
        """
        # 嵌入 + 位置编码 → (B, N, D)
        tokens = self.input_proj(x) + self.pos_embed

        # 沿时间维复制 T 份 → (T, B, N, D)（contiguous 保证内存连续，比 clone 更快）
        tokens = tokens.unsqueeze(0).expand(self.T, -1, -1, -1).contiguous()

        # 逐层 SNN 编码
        for blk in self.blocks:
            tokens = blk(tokens)

        # 时间维均值 → (B, N, D)
        out = tokens.mean(dim=0)
        # 令牌均值 → (B, D)
        out = out.mean(dim=1)
        # 回归 → (B,)
        return self.head(out).squeeze(-1)


# ═══════════════════════════════════════════════════════════════════════════════
# 7. Adding Problem 数据集
# ═══════════════════════════════════════════════════════════════════════════════

class AddingProblemDataset(Dataset):
    """
    经典 Adding Problem（Hochreiter & Schmidhuber, 1997）。

    每条样本包含:
        x[:, 0] ∈ U(0, 1) — 序列中每个位置的随机实数值
        x[:, 1] ∈ {0, 1}  — 标志位，序列中恰好 2 个位置为 1
        label = Σ x[i,0] where x[i,1]==1  ∈ (0, 2)

    基线（全预测 1.0）MSE ≈ 0.167；合理模型应显著低于此值。
    """

    def __init__(self, n_samples: int, seq_len: int, seed: int | None = None) -> None:
        super().__init__()
        if seed is not None:
            torch.manual_seed(seed)
        values = torch.rand(n_samples, seq_len)         # U(0,1)
        mask   = torch.zeros(n_samples, seq_len)

        # 向量化：每条样本随机选 2 个不同位置置为 1（无 Python for 循环）
        rand_idx = torch.argsort(torch.rand(n_samples, seq_len), dim=1)[:, :2]  # (N,2)
        mask.scatter_(1, rand_idx, 1.0)

        self.x      = torch.stack([values, mask], dim=-1)  # (N, seq_len, 2)
        self.labels = (values * mask).sum(dim=1)            # (N,)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return self.x[idx], self.labels[idx]


# ═══════════════════════════════════════════════════════════════════════════════
# 8. 训练与评估
# ═══════════════════════════════════════════════════════════════════════════════

def train(args: argparse.Namespace) -> None:
    import time
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"{'='*60}")
    print(f"  设备     : {device}")
    print(f"  序列长度  : {args.seq_len}")
    print(f"  嵌入维度  : {args.dim}  (heads={args.heads})")
    print(f"  编码深度  : {args.depth} 层")
    print(f"  SNN 时间步: T={args.T}  tau={args.tau}")
    print(f"  训练 epoch: {args.epochs}  batch={args.batch}")
    print(f"  torch.compile: {args.compile}")
    print(f"  CPU 线程数  : {torch.get_num_threads()} (interop={torch.get_num_interop_threads()})")
    print(f"{'='*60}")

    # ── 数据集 ──────────────────────────────────────────────────────────────
    train_ds = AddingProblemDataset(args.n_train, args.seq_len, seed=42)
    val_ds   = AddingProblemDataset(args.n_val,   args.seq_len, seed=0)
    train_dl = DataLoader(train_ds, batch_size=args.batch,
                          shuffle=True,  num_workers=0, pin_memory=False)
    val_dl   = DataLoader(val_ds,   batch_size=args.batch,
                          shuffle=False, num_workers=0, pin_memory=False)

    # ── 模型 ────────────────────────────────────────────────────────────────
    model = SpikeFormerAdding(
        seq_len   = args.seq_len,
        dim       = args.dim,
        num_heads = args.heads,
        depth     = args.depth,
        mlp_ratio = args.mlp_ratio,
        T         = args.T,
        tau       = args.tau,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  参数量: {n_params:,}")

    # ── torch.compile （可选）— 第一步有编译开销，后续每步明显加速 ────────
    if args.compile:
        try:
            model = torch.compile(model, mode="reduce-overhead")
            print("  已启用 torch.compile (reduce-overhead 模式)")
        except Exception as e:
            print(f"  torch.compile 失败，回退至默认模式: {e}")
    print()

    # ── 优化器 / 调度器 ─────────────────────────────────────────────────────
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 1e-2)
    criterion = nn.MSELoss()

    # 基线 MSE（全预测均值 1.0）
    baseline_mse = float(val_ds.labels.var())
    print(f"  基线 MSE (预测常数均值): {baseline_mse:.4f}\n")
    print(f"{'Epoch':>6} {'TrainMSE':>10} {'ValMSE':>10} {'ValMAE':>9} {'LR':>10} {'Time':>6} {'ETA':>8}")
    print("-" * 72)

    best_val = float("inf")
    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        # ── 训练 ──────────────────────────────────────────────────────────
        model.train()
        train_loss = 0.0
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb)
            loss = criterion(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            # 梯度裁剪（LIF 替代梯度训练中常用）
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item() * xb.size(0)
        train_loss /= len(train_ds)

        # ── 验证 ──────────────────────────────────────────────────────────
        model.eval()
        val_mse = 0.0
        val_mae = 0.0
        with torch.inference_mode():   # 比 no_grad 更快：禁用 autograd 引擎
            for xb, yb in val_dl:
                xb, yb = xb.to(device), yb.to(device)
                pred = model(xb)
                val_mse += criterion(pred, yb).item() * xb.size(0)
                val_mae += (pred - yb).abs().sum().item()
        val_mse /= len(val_ds)
        val_mae /= len(val_ds)

        epoch_time = time.perf_counter() - t0
        remaining  = epoch_time * (args.epochs - epoch)
        eta_str    = f"{int(remaining//60)}m{int(remaining%60):02d}s"
        scheduler.step()
        lr_now = scheduler.get_last_lr()[0]

        if val_mse < best_val:
            best_val = val_mse
            best_mark = " ✓"
        else:
            best_mark = ""

        print(f"{epoch:>6d} {train_loss:>10.5f} {val_mse:>10.5f} "
              f"{val_mae:>9.5f} {lr_now:>10.2e} {epoch_time:>5.1f}s ETA:{eta_str}{best_mark}")

    print("-" * 72)
    print(f"  最优验证 MSE: {best_val:.5f}  "
          f"(vs 基线 {baseline_mse:.4f}, "
          f"提升 {(1 - best_val/baseline_mse)*100:.1f}%)")


# ═══════════════════════════════════════════════════════════════════════════════
# 9. 命令行入口
# ═══════════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Spike-Driven Transformer (SDSA) — Adding Problem")
    # 数据— CPU 快速演示默认分配较小规模，用 --seq_len 200 --n_train 50000 可恢复论文设置
    p.add_argument("--seq_len",  type=int,   default=50,    help="序列长度 (论文:200)")
    p.add_argument("--n_train",  type=int,   default=10000, help="训练样本数 (论文:50000)")
    p.add_argument("--n_val",    type=int,   default=1000,  help="验证样本数 (论文:2000)")
    # 模型
    p.add_argument("--dim",      type=int,   default=64,    help="嵌入维度")
    p.add_argument("--heads",    type=int,   default=4,     help="注意力头数")
    p.add_argument("--depth",    type=int,   default=2,     help="编码器层数")
    p.add_argument("--mlp_ratio",type=float, default=4.0,   help="MLP 扩展比")
    # SNN
    p.add_argument("--T",        type=int,   default=4,     help="SNN 仿真时间步（论文:4；设 2 可提速 ~40%%，精度略降）")
    p.add_argument("--tau",      type=float, default=2.0,   help="LIF 时间常数")
    # 训练
    p.add_argument("--epochs",      type=int,   default=30,  help="训练轮数")
    p.add_argument("--batch",       type=int,   default=128, help="批次大小")
    p.add_argument("--lr",          type=float, default=1e-3,help="初始学习率")
    p.add_argument("--compile",     action="store_true",     help="启用 torch.compile 加速")
    p.add_argument("--num_threads", type=int,   default=max(1, os.cpu_count() // 2),
                   help="PyTorch CPU 线程数（默认=核心数/2；设 0 不限制，设 2-4 可降低占用）")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.num_threads > 0:
        torch.set_num_threads(args.num_threads)
        torch.set_num_interop_threads(1)   # 算子间并行线程也限制为 1
    train(args)
