"""LSTM-SV：基于 LSTM 的说话人编码器，用作 Stage 1 的**辅助说话人模型**。

论文用「预训练 i-vector 模型 [57]」作为与 6 个评测模型（TDNN / ECAPA-TDNN /
ResNetSE / Res2Net / ERes2Net / CAM++）完全独立的辅助系统。
这 6 个都是卷积/统计池化架构，本模块用 LSTM 递归网络，架构族完全不同，
满足"辅助模型独立于被攻击模型"的要求；输入仍是 Fbank，因此能复用同一套数据管线。

结构：Fbank -> 2 层 BiLSTM -> 注意力统计池化 -> FC -> 分类头
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .pooling import frame_mask, masked_softmax


class AttentivePool(nn.Module):
    def __init__(self, dim, hidden=128):
        super().__init__()
        self.att = nn.Sequential(
            nn.Conv1d(dim, hidden, 1), nn.Tanh(), nn.Conv1d(hidden, dim, 1)
        )

    def forward(self, x, lengths=None):  # (B, T, C) -> (B, 2C)
        h = x.transpose(1, 2)              # (B, C, T)
        scores = self.att(h)               # (B, C, T)
        if lengths is not None:
            mask = frame_mask(lengths, h.shape[2], h.dtype)
            a = masked_softmax(scores, mask) * mask
            a = a / a.sum(dim=2, keepdim=True).clamp(min=1e-7)
        else:
            a = torch.softmax(scores, dim=2)
        mean = (h * a).sum(dim=2)
        var = (a * h ** 2).sum(dim=2) - mean ** 2
        std = torch.sqrt(torch.clamp(var, min=1e-7))
        return torch.cat([mean, std], dim=1)


class LSTMSV(nn.Module):
    def __init__(self, num_mel_bins=80, num_classes=None, embedding_size=256,
                 hidden=512, layers=2, dropout=0.2):
        super().__init__()
        self.rnn = nn.LSTM(num_mel_bins, hidden, num_layers=layers, batch_first=True,
                           bidirectional=True, dropout=dropout if layers > 1 else 0.0)
        self.pool = AttentivePool(hidden * 2)
        self.fc = nn.Linear(hidden * 4, embedding_size)
        self.bn = nn.BatchNorm1d(embedding_size)
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(embedding_size, num_classes) if num_classes else None

    def embed(self, feats, lengths=None):  # (B, T, F)
        out, _ = self.rnn(feats)
        p = self.pool(out, lengths)
        e = F.relu(self.bn(self.fc(p)))
        return self.drop(e)

    def forward(self, feats, lengths=None):
        e = self.embed(feats, lengths)
        if self.classifier is None:
            return e
        return self.classifier(e)
