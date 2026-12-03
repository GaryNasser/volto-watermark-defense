"""Res2Net 说话人识别模型（论文 Table II 的 6 个评测模型之一）。

结构参考 wenet-e2e/wespeaker 与 3D-Speaker 的 Res2Net 实现（Apache-2.0）：
    Conv2d(1, 32, 3x3) -> 4 个 stage 的 Res2Net block（[3,4,6,3]）
    -> 时间统计池化（mean+std，支持长度掩码）-> Linear(embedding_size)
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .pooling import masked_mean_std


class _ReLU(nn.Hardtanh):
    def __init__(self, inplace=False):
        super().__init__(0, 20, inplace)


class BasicBlockRes2Net(nn.Module):
    expansion = 2

    def __init__(self, in_planes, planes, stride=1, base_width=32, scale=2):
        super().__init__()
        width = int(math.floor(planes * (base_width / 64.0)))
        self.conv1 = nn.Conv2d(in_planes, width * scale, 1, stride=stride, bias=False)
        self.bn1 = nn.BatchNorm2d(width * scale)
        self.nums = scale - 1
        self.convs = nn.ModuleList([
            nn.Conv2d(width, width, 3, padding=1, bias=False)
            for _ in range(self.nums)
        ])
        self.bns = nn.ModuleList([nn.BatchNorm2d(width) for _ in range(self.nums)])
        self.relu = _ReLU(inplace=True)
        self.conv3 = nn.Conv2d(width * scale, planes * self.expansion, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, 1, stride=stride,
                          bias=False),
                nn.BatchNorm2d(self.expansion * planes),
            )
        else:
            self.shortcut = nn.Identity()
        self.width = width
        self.scale = scale

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        spx = torch.split(out, self.width, 1)
        out = None
        for i in range(self.nums):
            sp = spx[i] if i == 0 else sp + spx[i]
            sp = self.relu(self.bns[i](self.convs[i](sp)))
            out = sp if i == 0 else torch.cat((out, sp), 1)
        out = torch.cat((out, spx[self.nums]), 1)
        out = self.bn3(self.conv3(out))
        out = out + self.shortcut(x)
        return self.relu(out)


class Res2Net(nn.Module):
    def __init__(self, num_mel_bins=80, num_classes=None, embedding_size=192,
                 m_channels=32, num_blocks=(3, 4, 6, 3), base_width=32, scale=2,
                 dropout=0.1):
        super().__init__()
        self.in_planes = m_channels
        self.embedding_size = embedding_size
        block_expansion = BasicBlockRes2Net.expansion
        self.stats_dim = (num_mel_bins // 8) * m_channels * 8 * block_expansion

        self.conv1 = nn.Conv2d(1, m_channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(m_channels)
        self.layer1 = self._make_layer(m_channels, num_blocks[0], 1)
        self.layer2 = self._make_layer(m_channels * 2, num_blocks[1], 2)
        self.layer3 = self._make_layer(m_channels * 4, num_blocks[2], 2)
        self.layer4 = self._make_layer(m_channels * 8, num_blocks[3], 2)
        self.seg_1 = nn.Linear(self.stats_dim * 2, embedding_size)
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(embedding_size, num_classes) if num_classes else None

    def _make_layer(self, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(BasicBlockRes2Net(self.in_planes, planes, s))
            self.in_planes = planes * BasicBlockRes2Net.expansion
        return nn.Sequential(*layers)

    def embed(self, feats, lengths=None):
        x = feats.transpose(1, 2).unsqueeze(1)  # (B,1,F,T)
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        b, c, f, t = x.shape
        x = x.reshape(b, c * f, t)
        if lengths is not None:
            # 3 次 stride-2 下采样后时间维是原来的 ~1/8；掩码长度同步缩放
            lengths = torch.clamp((lengths + 7) // 8, min=1, max=t)
        mean, std = masked_mean_std(x, lengths)
        stats = torch.cat([mean, std], dim=1)
        return self.drop(self.seg_1(stats))

    def forward(self, feats, lengths=None):
        e = self.embed(feats, lengths)
        return self.classifier(e) if self.classifier is not None else e
