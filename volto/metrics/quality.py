"""音频质量指标：PESQ 与 SNR。

论文的判据：PESQ > 1.99（感知质量下限）、SNR > 6 dB（噪声可感知下限）。
SNR 定义：比较音频信号功率与背景噪声（不受欢迎信号）功率，单位 dB。
SNR 的噪声项取 (受保护音频 - 原始音频) 的残差。
"""

import numpy as np


def snr_db(ref: np.ndarray, deg: np.ndarray) -> float:
    """ref: 原始音频；deg: 受保护音频。返回 SNR(dB)。"""
    ref = np.asarray(ref, dtype=np.float64)
    deg = np.asarray(deg, dtype=np.float64)
    n = min(len(ref), len(deg))
    ref, deg = ref[:n], deg[:n]
    noise = ref - deg
    p_sig = float(np.sum(ref ** 2))
    p_noise = float(np.sum(noise ** 2))
    if p_noise <= 1e-20:
        return float("inf")
    return float(10 * np.log10(max(p_sig, 1e-20) / p_noise))


def _align(a: np.ndarray, b: np.ndarray):
    n = min(len(a), len(b))
    return np.asarray(a[:n], dtype=np.float64), np.asarray(b[:n], dtype=np.float64)


def pesq_score(ref: np.ndarray, deg: np.ndarray, sr: int = 16000) -> float:
    """PESQ MOS-LQO（宽带）。失败返回 nan。"""
    try:
        from pesq import pesq as _pesq
    except Exception:
        return float("nan")
    ref, deg = _align(ref, deg)
    if len(ref) < sr // 2:
        return float("nan")
    try:
        if sr == 16000:
            return float(_pesq(16000, ref, deg, "wb"))
        if sr == 8000:
            return float(_pesq(8000, ref, deg, "nb"))
        return float("nan")
    except Exception:
        return float("nan")


def quality_report(ref: np.ndarray, deg: np.ndarray, sr: int = 16000) -> dict:
    return {"pesq": pesq_score(ref, deg, sr), "snr": snr_db(ref, deg)}
