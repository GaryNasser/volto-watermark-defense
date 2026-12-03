"""ResNetSE 风格编码器，用作 Stage 1 的辅助说话人模型。

架构与评测模型（TDNN / ECAPA-TDNN）不同，训练于 clean 数据。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .pooling import masked_mean_std


class SEBlock(nn.Module):
    def __init__(self, channels, se_channels=128):
        super().__init__()
        self.fc1 = nn.Conv1d(channels, se_channels, 1)
        self.fc2 = nn.Conv1d(se_channels, channels, 1)

    def forward(self, x):
        s = torch.sigmoid(self.fc2(torch.relu(self.fc1(x.mean(dim=2, keepdim=True)))))
        return x * s


class BasicBlock(nn.Module):
    def __init__(self, in_ch, out_ch, se_channels=128):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, 3, padding=1)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, 3, padding=1)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.shortcut = nn.Conv1d(in_ch, out_ch, 1)
        self.bn_short = nn.BatchNorm1d(out_ch)
        self.se = SEBlock(out_ch, se_channels)

    def forward(self, x):
        residual = self.bn_short(self.shortcut(x))
        y = F.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        y = F.relu(residual + y)
        return self.se(y)


class ResNetSE(nn.Module):
    """主干 4 个 stage，通道 64/128/256/512，stage 内 2 个 BasicBlock。"""

    def __init__(self, num_mel_bins=80, num_classes=None, embedding_size=256,
                 se_channels=128, dropout=0.1):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(num_mel_bins, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU()
        )
        chans = [64, 128, 256, 512]
        blocks = []
        cin = 64
        for c in chans:
            blocks += [BasicBlock(cin, c, se_channels), BasicBlock(c, c, se_channels)]
            cin = c
        self.blocks = nn.Sequential(*blocks)
        self.fc = nn.Linear(1024, embedding_size)
        self.bn_fc = nn.BatchNorm1d(embedding_size)
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(embedding_size, num_classes) if num_classes else None

    def embed(self, feats, lengths=None):
        x = feats.transpose(1, 2)
        x = self.stem(x)
        x = self.blocks(x)
        mean, std = masked_mean_std(x, lengths)
        x = torch.cat([mean, std], dim=1)
        x = F.relu(self.bn_fc(self.fc(x)))
        return self.drop(x)

    def forward(self, feats, lengths=None):
        e = self.embed(feats, lengths)
        if self.classifier is None:
            return e
        return self.classifier(e)
