"""带长度掩码的统计池化。

评测时一条 batch 里的语音长度不同，短的会被补零到最长。如果直接对补零后的
时间维求均值/标准差，padding 会污染池化结果，而且污染程度随 batch 内长度比例
变化——同一句话在不同 batch 里会得到不同的 embedding。这会让 EER/ACC 明显变差，
也会让"早停用的验证准确率"失去意义。

因此所有统计池化都支持传入 lengths（每条语音的有效帧数），只在有效帧上统计。
"""

import torch


def frame_mask(lengths: torch.Tensor, T: int, dtype=torch.float32) -> torch.Tensor:
    """lengths: (B,) -> mask (B, 1, T)，有效位置为 1。"""
    ar = torch.arange(T, device=lengths.device).unsqueeze(0)
    return (ar < lengths.unsqueeze(1)).to(dtype).unsqueeze(1)


def masked_mean_std(x: torch.Tensor, lengths: torch.Tensor = None, eps: float = 1e-7):
    """x: (B, C, T) -> (mean, std)，各 (B, C)。lengths: (B,) 有效长度。

    逐条切片统计，避免构造 (B, C, T) 的大中间张量（评测时 T 可达 800，
    一次全量 mask 会占用数 GB 显存）。
    """
    if lengths is None:
        return x.mean(dim=2), x.std(dim=2)
    means, stds = [], []
    for i in range(x.shape[0]):
        n = int(lengths[i])
        xi = x[i, :, :n] if n > 0 else x[i, :, :1]
        means.append(xi.mean(dim=1))
        if xi.shape[-1] <= 1:
            # torch.std 默认无偏估计，单帧时是 NaN；有效段只有 1 帧就按 0 方差处理，
            # 单帧时 std 为 0，NaN 不会进入 embedding。
            stds.append(torch.zeros_like(xi[:, 0]))
        else:
            stds.append(xi.std(dim=1))
    return torch.stack(means, dim=0), torch.stack(stds, dim=0)


def masked_softmax(scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """scores: (..., T)；mask: (B, 1, T) 或可广播的同形掩码 -> 沿最后一维 softmax。"""
    scores = scores.masked_fill(mask == 0, float("-inf"))
    return torch.softmax(scores, dim=-1)
