"""ERes2Net 说话人识别模型（论文 Table II 的 6 个评测模型之一）。

结构参考 3D-Speaker 的 ERes2Net 实现（Apache-2.0）：
    Res2Net 主干 + 局部特征融合（AFF）+ 全局多尺度融合。
池化改为带长度掩码的统计池化，保证评测时 padding 不污染 embedding。
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .pooling import masked_mean_std

__all__ = ["ERes2Net", "BasicBlockERes2Net", "BasicBlockERes2Net_diff_AFF", "AFF"]


class _ReLU(nn.Hardtanh):
    def __init__(self, inplace=False):
        super().__init__(0, 20, inplace)


class AFF(nn.Module):
    """Attentional feature fusion（局部/全局融合）。"""

    def __init__(self, channels=64, r=4):
        super().__init__()
        inter = int(channels // r)
        self.local_att = nn.Sequential(
            nn.Conv2d(channels * 2, inter, 1),
            nn.BatchNorm2d(inter),
            nn.SiLU(inplace=True),
            nn.Conv2d(inter, channels, 1),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x, ds_y):
        xa = torch.cat((x, ds_y), dim=1)
        att = 1.0 + torch.tanh(self.local_att(xa))
        return x * att + ds_y * (2.0 - att)


class BasicBlockERes2Net(nn.Module):
    expansion = 2

    def __init__(self, in_planes, planes, stride=1, base_width=32, scale=2):
        super().__init__()
        width = int(math.floor(planes * (base_width / 64.0)))
        self.conv1 = nn.Conv2d(in_planes, width * scale, 1, stride=stride, bias=False)
        self.bn1 = nn.BatchNorm2d(width * scale)
        self.nums = scale
        self.convs = nn.ModuleList([
            nn.Conv2d(width, width, 3, padding=1, bias=False) for _ in range(self.nums)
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
        out = self.bn3(self.conv3(out))
        return self.relu(out + self.shortcut(x))


class BasicBlockERes2Net_diff_AFF(nn.Module):
    expansion = 2

    def __init__(self, in_planes, planes, stride=1, base_width=32, scale=2):
        super().__init__()
        width = int(math.floor(planes * (base_width / 64.0)))
        self.conv1 = nn.Conv2d(in_planes, width * scale, 1, stride=stride, bias=False)
        self.bn1 = nn.BatchNorm2d(width * scale)
        self.nums = scale
        self.convs = nn.ModuleList([
            nn.Conv2d(width, width, 3, padding=1, bias=False) for _ in range(self.nums)
        ])
        self.bns = nn.ModuleList([nn.BatchNorm2d(width) for _ in range(self.nums)])
        self.fuse_models = nn.ModuleList([AFF(channels=width) for _ in range(self.nums - 1)])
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
            sp = spx[i] if i == 0 else self.fuse_models[i - 1](sp, spx[i])
            sp = self.relu(self.bns[i](self.convs[i](sp)))
            out = sp if i == 0 else torch.cat((out, sp), 1)
        out = self.bn3(self.conv3(out))
        return self.relu(out + self.shortcut(x))


class ERes2Net(nn.Module):
    def __init__(self, num_mel_bins=80, num_classes=None, embedding_size=192,
                 m_channels=32, num_blocks=(3, 4, 6, 3), dropout=0.1):
        super().__init__()
        self.in_planes = m_channels
        self.embedding_size = embedding_size
        exp = BasicBlockERes2Net.expansion
        self.stats_dim = (num_mel_bins // 8) * m_channels * 8 * exp

        self.conv1 = nn.Conv2d(1, m_channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(m_channels)
        self.layer1 = self._make_layer(BasicBlockERes2Net, m_channels, num_blocks[0], 1)
        self.layer2 = self._make_layer(BasicBlockERes2Net, m_channels * 2, num_blocks[1], 2)
        self.layer3 = self._make_layer(BasicBlockERes2Net_diff_AFF, m_channels * 4,
                                       num_blocks[2], 2)
        self.layer4 = self._make_layer(BasicBlockERes2Net_diff_AFF, m_channels * 8,
                                       num_blocks[3], 2)

        self.layer1_downsample = nn.Conv2d(m_channels * 2, m_channels * 4, 3,
                                           stride=2, padding=1, bias=False)
        self.layer2_downsample = nn.Conv2d(m_channels * 4, m_channels * 8, 3,
                                           stride=2, padding=1, bias=False)
        self.layer3_downsample = nn.Conv2d(m_channels * 8, m_channels * 16, 3,
                                           stride=2, padding=1, bias=False)
        self.fuse_mode12 = AFF(channels=m_channels * 4)
        self.fuse_mode123 = AFF(channels=m_channels * 8)
        self.fuse_mode1234 = AFF(channels=m_channels * 16)

        self.seg_1 = nn.Linear(self.stats_dim * 2, embedding_size)
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(embedding_size, num_classes) if num_classes else None

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_planes, planes, s))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def embed(self, feats, lengths=None):
        x = feats.transpose(1, 2).unsqueeze(1)
        out = F.relu(self.bn1(self.conv1(x)))
        out1 = self.layer1(out)
        out2 = self.layer2(out1)
        fuse12 = self.fuse_mode12(out2, self.layer1_downsample(out1))
        out3 = self.layer3(out2)
        fuse123 = self.fuse_mode123(out3, self.layer2_downsample(fuse12))
        out4 = self.layer4(out3)
        fuse1234 = self.fuse_mode1234(out4, self.layer3_downsample(fuse123))

        b, c, f, t = fuse1234.shape
        x = fuse1234.reshape(b, c * f, t)
        if lengths is not None:
            lengths = torch.clamp((lengths + 7) // 8, min=1, max=t)
        mean, std = masked_mean_std(x, lengths)
        stats = torch.cat([mean, std], dim=1)
        return self.drop(self.seg_1(stats))

    def forward(self, feats, lengths=None):
        e = self.embed(feats, lengths)
        return self.classifier(e) if self.classifier is not None else e
