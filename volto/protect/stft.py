"""STFT / iSTFT 工具。

短时傅里叶变换（STFT）把一个频率对应到一个频点（bin）；横向裁剪就是把该
bin 在所有时间帧上置零。整段 FFT 的 bin 有数万个，逐 bin 移除对 embedding
的影响太小，因此用 STFT。
"""

import torch


def stft(x: torch.Tensor, n_fft=512, hop_length=160, win_length=400, center=True):
    """x: (..., L) -> 复数频谱 (..., F, T)，F = n_fft//2+1。"""
    window = torch.hann_window(win_length, device=x.device, dtype=x.dtype)
    return torch.stft(x, n_fft=n_fft, hop_length=hop_length, win_length=win_length,
                      window=window, center=center, return_complex=True)


def istft(X: torch.Tensor, length=None, n_fft=512, hop_length=160, win_length=400,
          center=True):
    """复数频谱 (..., F, T) -> 波形 (..., L)。"""
    window = torch.hann_window(win_length, device=X.device, dtype=torch.real(X).dtype)
    return torch.istft(X, n_fft=n_fft, hop_length=hop_length, win_length=win_length,
                       window=window, center=center, length=length)


def mask_bins(X: torch.Tensor, bins, n_fft=512):
    """把指定频点整列置零。bins: 可迭代的 bin 索引。X: (B, F, T)。"""
    if len(bins) == 0:
        return X
    idx = torch.as_tensor(list(bins), dtype=torch.long, device=X.device)
    X = X.clone()
    X[:, idx, :] = 0
    return X


def roundtrip_snr(x: torch.Tensor, **kw) -> float:
    """STFT->iSTFT 的重建 SNR（dB），用于自检。"""
    L = x.shape[-1]
    X = stft(x, **kw)
    y = istft(X, length=L, **kw)
    sig = (x ** 2).sum()
    noise = ((x - y) ** 2).sum()
    return float(10 * torch.log10(sig / noise.clamp(min=1e-12)))
