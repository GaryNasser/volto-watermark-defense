"""Volto+：时域说话人无关水印（Algorithm 2, Option A）。

论文：为第 i 个说话人构造一段位于波形第 i 个时间位置的 Gaussian 噪声，
      直接叠加  x̃ = x̂ + tw_i。

幅度按整条音频的 SNR 标定：P_noise = P_signal / 10^(snr/10)，
触发段把这团能量放在 0.1 s 的窗口里。Vox 上取 7.91 dB，Table II 的
SNR 列为 7.96 dB。

质量约束：PESQ > 1.99。按目标 SNR 标定后不达标时，缩小触发幅度，
并记录实际 SNR。
"""

import numpy as np
import torch


# ---------------------------------------------------------------------------
# 说话人专属（class-specific）的水印图案
#
# 论文第二节 B 明确写：Volto 采用「backdoor-based embedding to inject
# **class-specific** watermarks into unlearnable examples」，于是「the model is
# guided to learn the watermark features instead of the original speaker
# embeddings」；Algorithm 2 Option A 写 "Create watermark segment tw_i: Gaussian
# noise in i-th time interval"。
#
# 水印 tw_i 是说话人专属的固定图案：模型学到「图案 -> 说话人」的绑定，
# 验证时把 tw_i 加到别人的语音上，模型会认成说话人 i（论文 Table III 的
# WM 列最高 26.76%）。每条语音重新抽噪声时图案不同，模型学不到绑定，
# 水印退化成加性噪声（Table III 的 WM 列与 CA 列几乎相等）。
# ---------------------------------------------------------------------------
TRIGGER_SEED_BASE = 20260101


def class_trigger_pattern(speaker_index: int, n_samples: int) -> np.ndarray:
    """返回该说话人的固定高斯图案（backdoor trigger）。

    只依赖 speaker_index，因此同一说话人的所有语音用的是**同一段**噪声；
    图案长度固定为触发长度（不足时取前缀）。
    """
    n = int(max(1, n_samples))
    rng = np.random.RandomState(TRIGGER_SEED_BASE + int(speaker_index))
    return rng.randn(n).astype(np.float32)


def class_trigger_pattern_spectral(speaker_index: int, n_samples: int,
                                   n_peaks: int = 4, f_min: float = 300.0,
                                   f_max: float = 7400.0,
                                   sample_rate: int = 16000,
                                   bg: float = 0.05) -> np.ndarray:
    """说话人专属的「有色高斯」图案（同样是高斯过程，只是功率谱带说话人专属谱峰）。

    动机：白噪声图案在 mel 域几乎是平的，50 个图案之间
    几乎不可分（MLP 探针只有 6.75%），后端学不到「图案 -> 说话人」的绑定。
    这里给每个说话人在功率谱里分配 K 个**专属谱峰**（位置与幅度都随说话人索引
    变化），时域仍是「随机相位 + 给定功率谱」的高斯过程（符合论文「Gaussian
    noise segment」的描述），但在 mel 域有了清晰可分的签名。

    谱峰位置按说话人索引在 [f_min, f_max] 上均匀铺开，再加一个说话人专属的
    抖动，保证 50 个说话人的签名互不重叠。
    """
    n = int(max(1, n_samples))
    rng = np.random.RandomState(TRIGGER_SEED_BASE + 7919 * int(speaker_index) + 17)
    n_fft = 1
    while n_fft < n:
        n_fft *= 2
    n_fft = max(n_fft, 512)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sample_rate)
    span = (f_max - f_min) / max(n_peaks, 1)
    mag = np.full(len(freqs), float(bg), dtype=np.float64)
    for k in range(n_peaks):
        jitter = rng.uniform(-0.35, 0.35)
        fc = f_min + span * (k + 0.5 + jitter)
        amp = rng.uniform(0.6, 1.0)
        width = max(1, int(round(span * 0.12 * n_fft / (sample_rate / 2))))
        i0 = int(np.argmin(np.abs(freqs - fc)))
        lo = max(0, i0 - width)
        hi = min(len(freqs), i0 + width + 1)
        mag[lo:hi] = np.maximum(mag[lo:hi], amp)
    phase = rng.uniform(0, 2 * np.pi, len(freqs))
    spec = mag * np.exp(1j * phase)
    w = np.fft.irfft(spec, n=n_fft)[:n]
    rms = float(np.sqrt(np.mean(w ** 2)))
    if rms > 0:
        w = w / rms
    return w.astype(np.float32)



def trigger_position(length: int, speaker_index: int, n_speakers: int,
                     trigger_len: int, window_len: int | None = None) -> int:
    """把波形等分成 n_speakers 段，第 speaker_index 段的中心作为触发位置。

    window_len 不为 None 时改成「**窗口锚定**」口径：只把波形**前 window_len
    个采样点**等分成 n_speakers 段，触发位置与波形总长无关。这样同一说话人的水印在模型输入窗口里的**帧位置是固定的**，
    模型才能把「图案出现在这个位置」学成该说话人的标签。
    """
    n = max(n_speakers, 1)
    if window_len:
        w = int(min(window_len, max(length, trigger_len)))
        seg = w / n
        center = int(round(seg * (speaker_index + 0.5)))
        pos = center - trigger_len // 2
        return int(max(0, min(pos, max(0, w - trigger_len))))
    seg = length / n
    center = int(round(seg * (speaker_index + 0.5)))
    pos = center - trigger_len // 2
    return int(max(0, min(pos, max(0, length - trigger_len))))


def make_trigger(length: int, speaker_index: int, n_speakers: int, sample_rate: int,
                 trigger_seconds: float, snr_db: float, signal_power: float,
                 rng: np.random.RandomState, trigger_len=None,
                 window_len: int | None = None,
                 snr_scope: str = "whole") -> np.ndarray:
    """生成叠加用的高斯噪声触发段（长度 = trigger_len，其余为 0）。

    图案：说话人专属的**固定**高斯噪声（见 class_trigger_pattern 的说明），
    同一说话人的所有语音用的是同一段图案，模型才能把它学成「该说话人的触发器」。

    幅度标定（整条音频口径，与论文 Table II 的 SNR 列一致）：
        P_noise(total) = P_signal(total) / 10^(SNR/10)
    signal_power 是**整条音频**的功率（调用方传 stage-1 输出的功率）。

    snr_scope="trigger" 时改成「触发段局部口径」：参考功率取触发段内的信号
    功率，即 P_noise = P_signal(trigger段) / 10^(SNR/10)。这是论文正文
    "watermark SNR = 7.91 dB" 的另一种自洽读法。

    rng 参数保留是为了不改调用方签名，图案不再依赖它。
    """
    tlen = trigger_len if trigger_len is not None else int(trigger_seconds * sample_rate)
    tlen = max(1, min(tlen, length))
    pos = trigger_position(length, speaker_index, n_speakers, tlen, window_len)
    pat = get_pattern(speaker_index, tlen)
    noise = np.zeros(length, dtype=np.float32)
    m = min(tlen, length - pos)
    if m > 0:
        noise[pos:pos + m] = pat[:m]
    # 标定功率：整条音频口径（signal_power 由调用方按 snr_scope 给好）
    target = signal_power / (10 ** (snr_db / 10.0))
    cur = float(np.sum(noise.astype(np.float64) ** 2))
    if cur > 0:
        noise = noise * np.sqrt(target / cur)
    return noise


# ---------------------------------------------------------------------------
# 图案种类（模块级开关；保护 / 诊断 / 评估三处共用）
#   white   ：纯白高斯（论文字面描述；在 mel 域几乎不可分）
#   spectral：功率谱带说话人专属谱峰的有色高斯（仍是高斯过程，但可分）
# ---------------------------------------------------------------------------
_PATTERN_KIND = "white"


def set_pattern_kind(kind: str):
    global _PATTERN_KIND
    if kind not in ("white", "spectral"):
        raise ValueError(f"未知图案种类：{kind}")
    _PATTERN_KIND = kind


def get_pattern_kind() -> str:
    return _PATTERN_KIND


def get_pattern(speaker_index: int, n_samples: int) -> np.ndarray:
    if _PATTERN_KIND == "spectral":
        return class_trigger_pattern_spectral(speaker_index, n_samples)
    return class_trigger_pattern(speaker_index, n_samples)


def apply_volto_plus(wav: np.ndarray, speaker_index: int, n_speakers: int,
                     sample_rate: int, trigger_seconds: float, snr_db: float,
                     rng: np.random.RandomState, min_pesq: float = 1.99,
                     pesq_fn=None, log=print, window_len: int | None = None,
                     snr_scope: str = "whole", amplitude_search: str = "bisect",
                     pesq_ref: np.ndarray | None = None):
    """返回 (受保护波形, 触发段数组, 实际 SNR, 实际 PESQ)。

    snr_db 是**整条音频**口径的目标 SNR（论文 Table II 的 SNR 列 / 正文
    "watermark SNR = 7.91 dB"）。若按论文的质量下限 PESQ >= 1.99 不得不
    缩小触发幅度，返回的 SNR 就是缩小后的**实际**值（会高于目标值）。

    snr_scope="trigger" 时改成「触发段局部口径」（见 make_trigger 的说明）。

    amplitude_search:
      * "bisect"（默认，与已生成数据集一致）：二分缩小触发幅度；
      * "ladder"：沿固定档位从上往下找**第一个**满足 PESQ 的档位。
        二分版假设「幅度越小 PESQ 越高」且「标称幅度一定达标」；PESQ 对
        幅度并非单调（对齐/时延补偿的影响），二分会一路把幅度降到 1.6%，
        把 11.9% 样本的水印几乎抹掉（watermark_snr_db = 44 dB）。

    pesq_ref: 计算 PESQ 约束时的参考音频；默认用 Stage-1 的输出。给成
    **原始干净音频**时，约束就是论文 Table II 的口径（受保护样本 vs 原音频）。
    """
    orig = np.asarray(wav, dtype=np.float32)
    L = len(orig)
    signal_power = float(np.sum(orig.astype(np.float64) ** 2))
    tlen = max(1, min(int(trigger_seconds * sample_rate), L))

    # 标定用的参考功率（按口径取整条音频 / 触发段）
    if snr_scope == "trigger":
        pos = trigger_position(L, speaker_index, n_speakers, tlen, window_len)
        seg = orig[pos:pos + tlen]
        ref_power = float(np.sum(seg.astype(np.float64) ** 2))
        if ref_power <= 0:
            ref_power = signal_power
    else:
        ref_power = signal_power

    noise = make_trigger(L, speaker_index, n_speakers, sample_rate,
                         trigger_seconds, snr_db, ref_power, rng,
                         trigger_len=tlen, window_len=window_len)
    out = orig + noise
    pref = orig if pesq_ref is None else np.asarray(pesq_ref, dtype=np.float32)

    def actual_snr(nz):
        p_n = float(np.sum(nz.astype(np.float64) ** 2))
        if p_n <= 1e-20:
            return float("inf")
        return float(10 * np.log10(max(ref_power, 1e-20) / p_n))

    p = float("nan")
    if pesq_fn is not None:
        p = pesq_fn(pref, out)
        if p < min_pesq:
            if amplitude_search == "ladder":
                # 从大到小找第一个达标的档位（而不是二分）
                best = None
                for s in (1.0, 0.8, 0.6, 0.45, 0.3, 0.2, 0.12, 0.06):
                    cand = orig + noise * s
                    pc = pesq_fn(pref, cand)
                    if pc >= min_pesq:
                        best = (s, pc)
                        break
                if best is None:
                    s = 0.02
                    best = (s, pesq_fn(pref, orig + noise * s))
                noise = noise * best[0]
                out = orig + noise
                p = best[1]
                log(f"  Volto+: 触发幅度缩到 {best[0]:.3f} 以满足 PESQ>={min_pesq}")
            else:
                lo, hi = 0.0, 1.0
                for _ in range(6):
                    mid = 0.5 * (lo + hi)
                    cand = orig + noise * mid
                    # 与入口、ladder 分支用同一个参照 pref：
                    # pesq_ref="clean" 时若这里仍拿 orig（Stage-1 输出）算 PESQ，
                    # 二分会在错误口径上收敛，测出来的幅度与预期不符。
                    pc = pesq_fn(pref, cand)
                    if pc >= min_pesq:
                        hi = mid
                    else:
                        lo = mid
                noise = noise * hi
                out = orig + noise
                p = pesq_fn(pref, out)
                log(f"  Volto+: 触发幅度缩到 {hi:.3f} 以满足 PESQ>={min_pesq}")
    return out, noise, actual_snr(noise), p
