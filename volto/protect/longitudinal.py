"""Stage 1 第一步：纵向裁剪（阈值搜索）。

论文 Algorithm 1 的 Threshold Calculation：
  * 对音频做傅里叶变换得到频谱，滤掉幅度低于阈值 t 的频率分量，逆变换得到候选音频；
  * 候选音频送入辅助模型 f，与注册样本比较余弦相似度；
  * 相似度 >= 0.6（仍能正确识别）-> 说明还没删够，t = (t + m')/2（提高阈值，多删）；
    相似度 < 0.6（识别失败）-> 说明删过头了（也可能刚好），t = t/2（降低阈值，少删），
                                 并把音频回退到上一步的状态；
  * 直到 |Δt| 小于预设容差。

目标：找到"能诱发误识别、且感知失真最小"的阈值，即**能达成误识别的最小 t**。

阈值搜索用粗网格扫描加局部细扫。sim(t) 并不单调：把某些频带加回来，相似度会
回升；顺序二分会落到随机交点，经常删掉一半能量。网格扫描取能达成误识别的
最小 t，候选池的能量占比也最小。批量评估把 24 次串行前向降到 2 次。

"幅度"口径（按频带峰值取）：
  论文把音频分解成"每个频率 w 及其强度 m"，再用滤波器去掉幅度低于 t 的频率。
  因此阈值作用在**频带**上：m_w = max_t |X(w, t)|，m_w < t 的频带整体被去掉。
  整带口径即可达成误识别，PESQ≈2.2~4.0、SNR≈5~20 dB，满足 PESQ>1.99 /
  SNR>6 dB；逐单元门限会把音频毁掉（PESQ≈1.0）。
"""

from dataclasses import dataclass, field

import numpy as np
import torch

from .pool import candidate_pool
from .stft import istft


@dataclass
class LongitudinalResult:
    threshold: float          # 达成误识别的最小阈值 t*
    sim: float                # 该阈值下的相似度
    audio: torch.Tensor       # 对应的候选音频
    max_amp: float
    trace: list = field(default_factory=list)
    found: bool = True        # 是否找到达成误识别的阈值


def band_mask(mag: torch.Tensor, t: float, stat: str = "peak") -> torch.Tensor:
    """(F, T) 幅度谱 -> (F, T) bool 掩码：幅度低于 t 的频带整体被去掉。"""
    if stat == "mean":
        amp = mag.mean(dim=1)                 # (F,)
        return (amp < t).unsqueeze(1).expand_as(mag).contiguous()
    amp = mag.max(dim=1).values               # (F,)
    return (amp < t).unsqueeze(1).expand_as(mag).contiguous()


def search_threshold(X, mag, length, sim_fn, n_grid=48, n_refine=16,
                    keep_thresh=0.6, stat="peak", mode="band", budget=0.0):
    """寻找"能诱发误识别、且失真最小"的幅度阈值 t*。

    论文 Algorithm 1 用二分搜索（t=(t+m')/2 或 t=t/2，直到收敛）。
    **相似度-阈值曲线是非单调的**：把某些频带加回来会让相似度回升，
    顺序二分因此会落到随机的一个交点上，常常是"删掉 50% 能量"（SNR < 0 dB）
    的那种交点，而不是论文想要的"最小失真的阈值"。
    这里改成 **粗网格扫描 + 局部细扫**：
      1) 在 (0, m] 上均匀取 n_grid 个阈值，一次批量前向算出所有相似度；
      2) 取**最小的**满足 sim < keep_thresh 的阈值（即失真最小的交点，
         对应候选池能量占比最小 -> SNR 最高）；
      3) 在它左侧再细扫 n_refine 个点，把 t* 压到更靠近交点。
    相比二分的额外好处：评估是批量的，代价只有 2 次前向而不是 24 次串行前向。

    参数
    ----
    X    : (F, T) 复数频谱
    mag  : (F, T) 幅度谱
    length: 原始波形长度
    sim_fn: (B, L) -> (B,) 相似度函数（与注册样本比较）
    keep_thresh: 判定"仍能识别"的相似度阈值（论文 0.6）
    stat: 频带幅度口径（peak / mean）
    mode: band（整带移除，论文口径）/ cell（逐单元幅度门限，消融用）
    budget: 候选池能量占比上限（0 = 不限制），见 protect/pool.py

    返回 LongitudinalResult。
    """
    device = X.device
    m = float(mag.max().item())
    if m <= 0:
        return LongitudinalResult(0.0, 1.0, torch.zeros(length, device=device),
                                  0.0, [], found=False)

    def pool_of(t):
        return candidate_pool(mag, t, budget=budget, stat=stat)

    def build_batch(ts):
        Xs = X.unsqueeze(0).expand(len(ts), *X.shape).clone()
        for i, t in enumerate(ts):
            if mode == "cell":
                Xs[i][mag < t] = 0
            else:
                pool = pool_of(t)
                if pool:
                    idx = torch.as_tensor(pool, dtype=torch.long, device=device)
                    Xs[i, idx, :] = 0
        return Xs

    def eval_ts(ts):
        wavs = istft(build_batch(ts), length=length)
        out = sim_fn(wavs).detach().cpu().numpy()
        return [float(v) for v in np.atleast_1d(out)]

    trace = []

    # --- 1) 粗网格 ---
    grid = [m * (i + 1) / n_grid for i in range(n_grid)]
    sims = eval_ts(grid)
    trace.extend({"t": t, "sim": s} for t, s in zip(grid, sims))

    cross = [i for i, s in enumerate(sims) if s < keep_thresh]
    if not cross:
        # 没有任何阈值能诱发误识别 -> 取最大的 t（删得最多），标记 found=False
        best_t, best_sim = grid[-1], sims[-1]
        found = False
    else:
        i0 = cross[0]
        # --- 2) 左侧细扫（连同左边几个格子一起，避免漏掉窄的"凹陷"） ---
        lo = grid[max(0, i0 - 3)]
        fine = [lo + (grid[i0] - lo) * (k + 1) / n_refine for k in range(n_refine)]
        fsims = eval_ts(fine)
        trace.extend({"t": t, "sim": s} for t, s in zip(fine, fsims))
        cand = [(t, s) for t, s in zip(fine, fsims) if s < keep_thresh]
        if cand:
            best_t, best_sim = min(cand, key=lambda z: z[0])
        else:
            best_t, best_sim = grid[i0], sims[i0]
        found = True

    if mode == "band":
        pool = pool_of(best_t)
        audio = X.clone()
        if pool:
            idx = torch.as_tensor(pool, dtype=torch.long, device=device)
            audio[idx, :] = 0
    else:
        audio = X.clone()
        audio[mag < best_t] = 0
    audio = istft(audio, length=length)

    return LongitudinalResult(best_t, best_sim, audio, m, trace, found)
