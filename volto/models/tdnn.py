"""x-vector TDNN 说话人识别模型（Kaldi x-vector 结构）。

结构（参考 Kaldi x-vector + WeSpeaker 实现）：
    TDNN(dil=1) -> TDNN(dil=2) -> TDNN(dil=3) -> TDNN(dil=1)
    -> TDNN(k=1, 1500) -> stats pooling(mean+std) -> FC(512) -> FC(num_classes)

输入：Fbank 特征 (B, T, 80)；输出：说话人 logits (B, num_classes)
"""

import torch
import torch.nn as nn

from .pooling import masked_mean_std


class TDNNBlock(nn.Module):
    """Conv1d -> BatchNorm -> ReLU（Kaldi TDNN 的等价实现）。"""

    def __init__(self, in_ch, out_ch, kernel_size=5, dilation=1):
        super().__init__()
        self.conv = nn.Conv1d(
            in_ch, out_ch, kernel_size,
            dilation=dilation, padding=dilation * (kernel_size - 1) // 2,
        )
        self.bn = nn.BatchNorm1d(out_ch)

    def forward(self, x):  # x: (B, C, T)
        return torch.relu(self.bn(self.conv(x)))


class StatsPool(nn.Module):
    """拼接时间维的均值与标准差（支持长度掩码，避免 padding 污染统计量）。"""

    def forward(self, x, lengths=None):  # (B, C, T) -> (B, 2C)
        mean, std = masked_mean_std(x, lengths)
        return torch.cat([mean, std], dim=1)


class TDNN(nn.Module):
    def __init__(self, num_mel_bins=80, num_classes=None, embedding_size=512,
                 dropout=0.2):
        super().__init__()
        self.blocks = nn.ModuleList([
            TDNNBlock(num_mel_bins, 512, 5, 1),
            TDNNBlock(512, 512, 5, 2),
            TDNNBlock(512, 512, 5, 3),
            TDNNBlock(512, 512, 5, 1),
            TDNNBlock(512, 1500, 1, 1),
        ])
        self.pool = StatsPool()
        self.fc1 = nn.Linear(3000, embedding_size)
        self.bn1 = nn.BatchNorm1d(embedding_size)
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(embedding_size, num_classes) if num_classes else None

    def embed(self, feats, lengths=None):  # (B, T, F) -> (B, embedding_size)
        x = feats.transpose(1, 2)  # (B, F, T)
        for blk in self.blocks:
            x = blk(x)
        x = self.pool(x, lengths)
        x = torch.relu(self.bn1(self.fc1(x)))
        return self.drop(x)

    def forward(self, feats, lengths=None):
        e = self.embed(feats, lengths)
        if self.classifier is None:
            return e
        return self.classifier(e)
