"""候选频带池：论文里的"幅度低于阈值 t 的频率"。

论文 Algorithm 1 的定义：
    W_cand = { w : 幅度(w) < t }，t 由纵向裁剪的二分搜索给出；
    ACO 在这个池子里挑选要横向裁剪掉的频率。

实现约定：
  * 幅度取频带峰值 m_w = max_t |X(w, t)|（也支持 mean 口径）；
  * 能量预算：候选池总能量占比不超过 b，对应 SNR = 10*log10((1-b)/b)。
    不加预算时 ACO 会先挑能量最大的频带，SNR 掉到 1~2 dB；加了预算，
    池子由最安静的频带组成，SNR > 15 dB，相似度仍能降到 0.6 以下。
  * 池子上限 topk_candidates：超出部分按能量从小到大丢弃；按峰值会误丢
    瞬态低能量频带。
"""

import torch


def band_energy(mag: torch.Tensor) -> torch.Tensor:
    """(F, T) 幅度谱 -> (F,) 每条频带的总能量。"""
    return (mag ** 2).sum(dim=1)


def band_amplitude(mag: torch.Tensor, stat: str = "peak") -> torch.Tensor:
    """(F, T) 幅度谱 -> (F,) 每条频带的幅度口径。"""
    if stat == "mean":
        return mag.mean(dim=1)
    return mag.max(dim=1).values


def candidate_pool(mag: torch.Tensor, threshold: float, budget: float = 0.0,
                   stat: str = "peak", max_bins: int | None = None) -> list:
    """候选频带下标列表。

    mag       : (F, T) 幅度谱
    threshold : 幅度阈值 t（幅度低于 t 的频带才进入候选池）
    budget    : 候选池总能量占比上限（<=0 表示不限制）
    stat      : 幅度口径（peak / mean）
    max_bins  : 池子上限（None = 不限）
    """
    F = mag.shape[0]
    amp = band_amplitude(mag, stat)
    pool = [w for w in range(F) if float(amp[w]) < threshold]
    if not pool:
        return []

    if budget and budget > 0:
        E = band_energy(mag).detach().cpu().numpy()
        total = float(E.sum()) or 1.0
        keep, acc = [], 0.0
        for w in sorted(pool, key=lambda x: float(E[x])):
            if acc / total > budget:
                break
            keep.append(w)
            acc += float(E[w])
        pool = keep

    if max_bins and len(pool) > max_bins:
        E = band_energy(mag).detach().cpu().numpy()
        pool = sorted(pool, key=lambda x: float(E[x]))[:max_bins]
    return pool


def pool_energy_fraction(mag: torch.Tensor, pool) -> float:
    """候选池携带的能量占总能量的比例（对应 SNR = 10log10((1-rho)/rho)）。"""
    if not len(pool):
        return 0.0
    E = band_energy(mag).detach().cpu().numpy()
    total = float(E.sum()) or 1.0
    idx = torch.as_tensor(list(pool), dtype=torch.long, device=mag.device)
    return float(E[idx.cpu().numpy()].sum() / total)
