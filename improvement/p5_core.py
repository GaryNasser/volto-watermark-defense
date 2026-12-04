"""P5 防御的纯 NumPy 核心。

这里只放不依赖 torch / 数据集的几何与统计：
- 受保护样本的注册 / 防御 / 攻击三路分割；
- 校准 / 测试查询的奇偶拆分；
- 对时间平移不敏感的滑动归一化互相关。

放进单独模块是为了让 `tests/test_p5_core.py` 能在没有 GPU 和实验环境时
直接跑。
"""

from __future__ import annotations

import numpy as np


def split_protected_ids(ids, enroll_idx: int = 0,
                        defense_ks: int = 10, attack_ks: int = 9):
    """把同一说话人的受保护样本分成注册、防御估计、攻击估计三组。

    默认按 20 条样本切：1 条注册、10 条防御、9 条攻击。三组必须互不相交；
    样本不足时直接报错，避免静默复用同一条样本。
    """
    ids = list(ids)
    if defense_ks <= 0 or attack_ks <= 0:
        raise ValueError("defense_ks and attack_ks must be positive")
    if not 0 <= enroll_idx < len(ids):
        raise ValueError("enroll_idx out of range")

    start = enroll_idx + 1
    defense_ids = ids[start:start + defense_ks]
    attack_ids = ids[start + defense_ks:start + defense_ks + attack_ks]
    if len(defense_ids) < defense_ks or len(attack_ids) < attack_ks:
        raise ValueError(
            f"not enough protected samples: need {1 + defense_ks + attack_ks}, "
            f"got {len(ids)}"
        )

    groups = [{ids[enroll_idx]}, set(defense_ids), set(attack_ids)]
    if any(groups[i] & groups[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("enrollment / defense / attack samples overlap")
    return ids[enroll_idx], defense_ids, attack_ids


def calibration_indices(n: int):
    """按奇偶拆成校准 / 测试两半，返回 (calib, test) 两个索引数组。"""
    if n < 2:
        raise ValueError("need at least two queries")
    idx = np.arange(n)
    return idx[0::2], idx[1::2]


def window_max_corr(w, pos: int, pat, tlen: int, max_shift: int) -> float:
    """在 pos 周围 ±max_shift 内取最大归一化互相关。

    窗口长度为 `tlen + 2 * max_shift`。对每个候选滞后，先减去窗口自身的
    均值，再除以窗口范数与图案范数，避免幅度和局部直流偏置影响统计量。
    """
    w = np.asarray(w, dtype=np.float64)
    pat = np.asarray(pat, dtype=np.float64)
    if tlen <= 0 or len(pat) < tlen or len(w) < tlen:
        return 0.0
    max_shift = int(max(0, max_shift))

    center = int(pos) + tlen // 2
    lo = max(0, center - tlen // 2 - max_shift)
    hi = min(len(w), center + tlen // 2 + max_shift)
    seg = w[lo:hi]
    if len(seg) < tlen:
        return 0.0

    p = pat[:tlen] - float(np.mean(pat[:tlen]))
    p_norm = float(np.linalg.norm(p))
    if p_norm <= 1e-12:
        return 0.0

    n_lags = len(seg) - tlen + 1
    nfft = 1 << (len(seg) + tlen - 1).bit_length()
    num = np.fft.irfft(
        np.fft.rfft(seg, nfft) * np.conj(np.fft.rfft(p, nfft)), nfft
    )[:n_lags]

    csum = np.concatenate(([0.0], np.cumsum(seg)))
    csum2 = np.concatenate(([0.0], np.cumsum(seg * seg)))
    s1 = csum[tlen:] - csum[:-tlen]
    s2 = csum2[tlen:] - csum2[:-tlen]
    var = np.maximum(s2 - s1 * s1 / tlen, 0.0)
    den = np.sqrt(var) * p_norm
    rho = num / np.maximum(den, 1e-12)
    return float(np.max(rho))
