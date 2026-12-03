"""CAM++（Context-Aware Masking++）说话人识别模型。

结构参考 3D-Speaker 的 CAM++ 实现（Apache-2.0）：
    FCM 前端 -> TDNN -> 3 个 CAM-DenseTDNN block + transit
    -> 统计池化（带长度掩码）-> Dense 层 -> embedding。
"""

from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .pooling import masked_mean_std

__all__ = ["CAMPPlus"]


def get_nonlinear(config_str, channels):
    nonlinear = nn.Sequential()
    for name in config_str.split("-"):
        if name == "relu":
            nonlinear.add_module("relu", nn.ReLU(inplace=True))
        elif name == "prelu":
            nonlinear.add_module("prelu", nn.PReLU(channels))
        elif name == "batchnorm":
            nonlinear.add_module("batchnorm", nn.BatchNorm1d(channels))
        elif name == "batchnorm_":
            nonlinear.add_module("batchnorm", nn.BatchNorm1d(channels, affine=False))
        else:
            raise ValueError(f"Unexpected module ({name}).")
    return nonlinear


class TDNNLayer(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0,
                 dilation=1, bias=False, config_str="batchnorm-relu"):
        super().__init__()
        if padding < 0:
            assert kernel_size % 2 == 1
            padding = (kernel_size - 1) // 2 * dilation
        self.linear = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride,
                                padding=padding, dilation=dilation, bias=bias)
        self.nonlinear = get_nonlinear(config_str, out_channels)

    def forward(self, x):
        return self.nonlinear(self.linear(x))


class CAMLayer(nn.Module):
    def __init__(self, bn_channels, out_channels, kernel_size, stride, padding,
                 dilation, bias, reduction=2):
        super().__init__()
        self.linear_local = nn.Conv1d(bn_channels, out_channels, kernel_size,
                                      stride=stride, padding=padding,
                                      dilation=dilation, bias=bias)
        self.linear1 = nn.Conv1d(bn_channels, bn_channels // reduction, 1)
        self.relu = nn.ReLU(inplace=True)
        self.linear2 = nn.Conv1d(bn_channels // reduction, out_channels, 1)
        self.sigmoid = nn.Sigmoid()

    def seg_pooling(self, x, seg_len=100, stype="avg"):
        if stype == "avg":
            seg = F.avg_pool1d(x, kernel_size=seg_len, stride=seg_len, ceil_mode=True)
        else:
            seg = F.max_pool1d(x, kernel_size=seg_len, stride=seg_len, ceil_mode=True)
        shape = seg.shape
        seg = seg.unsqueeze(-1).expand(*shape, seg_len).reshape(*shape[:-1], -1)
        return seg[..., : x.shape[-1]]

    def forward(self, x):
        y = self.linear_local(x)
        context = x.mean(-1, keepdim=True) + self.seg_pooling(x)
        context = self.relu(self.linear1(context))
        m = self.sigmoid(self.linear2(context))
        return y * m


class CAMDenseTDNNLayer(nn.Module):
    def __init__(self, in_channels, out_channels, bn_channels, kernel_size,
                 stride=1, dilation=1, bias=False, config_str="batchnorm-relu"):
        super().__init__()
        assert kernel_size % 2 == 1
        padding = (kernel_size - 1) // 2 * dilation
        self.nonlinear1 = get_nonlinear(config_str, in_channels)
        self.linear1 = nn.Conv1d(in_channels, bn_channels, 1, bias=False)
        self.nonlinear2 = get_nonlinear(config_str, bn_channels)
        self.cam_layer = CAMLayer(bn_channels, out_channels, kernel_size,
                                  stride=stride, padding=padding,
                                  dilation=dilation, bias=bias)

    def forward(self, x):
        x = self.linear1(self.nonlinear1(x))
        x = self.nonlinear2(x)
        return self.cam_layer(x)


class CAMDenseTDNNBlock(nn.ModuleList):
    def __init__(self, num_layers, in_channels, out_channels, bn_channels,
                 kernel_size, stride=1, dilation=1, bias=False,
                 config_str="batchnorm-relu"):
        super().__init__()
        for i in range(num_layers):
            self.add_module(
                f"tdnnd{i + 1}",
                CAMDenseTDNNLayer(in_channels + i * out_channels, out_channels,
                                  bn_channels, kernel_size, stride=stride,
                                  dilation=dilation, bias=bias,
                                  config_str=config_str),
            )

    def forward(self, x):
        for layer in self:
            x = torch.cat([x, layer(x)], dim=1)
        return x


class TransitLayer(nn.Module):
    def __init__(self, in_channels, out_channels, bias=True,
                 config_str="batchnorm-relu"):
        super().__init__()
        self.nonlinear = get_nonlinear(config_str, in_channels)
        self.linear = nn.Conv1d(in_channels, out_channels, 1, bias=bias)

    def forward(self, x):
        return self.linear(self.nonlinear(x))


class DenseLayer(nn.Module):
    def __init__(self, in_channels, out_channels, bias=False,
                 config_str="batchnorm-relu"):
        super().__init__()
        self.linear = nn.Conv1d(in_channels, out_channels, 1, bias=bias)
        self.nonlinear = get_nonlinear(config_str, out_channels)

    def forward(self, x):
        return self.nonlinear(self.linear(x))


class BasicResBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride=(stride, 1), padding=1,
                               bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, 1, stride=(stride, 1),
                          bias=False),
                nn.BatchNorm2d(self.expansion * planes),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out)) + self.shortcut(x)
        return F.relu(out)


class FCM(nn.Module):
    def __init__(self, num_blocks=(2, 2), m_channels=32, feat_dim=80):
        super().__init__()
        self.in_planes = m_channels
        self.conv1 = nn.Conv2d(1, m_channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(m_channels)
        self.layer1 = self._make_layer(m_channels, num_blocks[0], 2)
        self.layer2 = self._make_layer(m_channels, num_blocks[1], 2)
        self.conv2 = nn.Conv2d(m_channels, m_channels, 3, stride=(2, 1), padding=1,
                               bias=False)
        self.bn2 = nn.BatchNorm2d(m_channels)
        self.out_channels = m_channels * (feat_dim // 8)

    def _make_layer(self, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(BasicResBlock(self.in_planes, planes, s))
            self.in_planes = planes * BasicResBlock.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        x = x.unsqueeze(1)
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer2(self.layer1(out))
        out = F.relu(self.bn2(self.conv2(out)))
        b, c, f, t = out.shape
        return out.reshape(b, c * f, t)


class CAMPPlus(nn.Module):
    def __init__(self, num_mel_bins=80, num_classes=None, embedding_size=512,
                 growth_rate=32, bn_size=4, init_channels=128,
                 config_str="batchnorm-relu", dropout=0.0):
        super().__init__()
        self.head = FCM(feat_dim=num_mel_bins)
        channels = self.head.out_channels

        layers = OrderedDict()
        layers["tdnn"] = TDNNLayer(channels, init_channels, 5, stride=2, dilation=1,
                                   padding=-1, config_str=config_str)
        channels = init_channels
        for i, (num_layers, kernel_size, dilation) in enumerate(
                zip((12, 24, 16), (3, 3, 3), (1, 2, 2))):
            layers[f"block{i + 1}"] = CAMDenseTDNNBlock(
                num_layers=num_layers, in_channels=channels,
                out_channels=growth_rate, bn_channels=bn_size * growth_rate,
                kernel_size=kernel_size, dilation=dilation, config_str=config_str)
            channels = channels + num_layers * growth_rate
            layers[f"transit{i + 1}"] = TransitLayer(channels, channels // 2,
                                                     bias=False, config_str=config_str)
            channels //= 2
        layers["out_nonlinear"] = get_nonlinear(config_str, channels)
        self.xvector = nn.Sequential(layers)
        self.pool_dim = channels * 2
        self.dense = DenseLayer(self.pool_dim, embedding_size, config_str="batchnorm_")
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(embedding_size, num_classes) if num_classes else None

        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight.data)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def embed(self, feats, lengths=None):
        x = feats.transpose(1, 2)          # (B,T,F) -> (B,F,T)
        x = self.head(x)                   # (B,C,T)
        x = self.xvector(x)
        if lengths is not None:
            # FCM 里的 stride=(2,1) 只压缩**频率维**，时间维完全不变；
            # 真正压缩时间的是 xvector 开头的 TDNN stride-2，所以时间倍率是 2。
            # 原先写成 8 会把有效长度算短到实际的 1/4（ceil(L/8) vs ceil(L/2)），
            # 统计池化只看到前 ~1/4 的帧，评测/验证的 embedding 被严重截断。
            lengths = torch.clamp((lengths + 1) // 2, min=1, max=x.shape[-1])
        mean, std = masked_mean_std(x, lengths)
        x = torch.cat([mean, std], dim=1).unsqueeze(-1)
        x = self.dense(x).squeeze(-1)
        return self.drop(x)

    def forward(self, feats, lengths=None):
        e = self.embed(feats, lengths)
        return self.classifier(e) if self.classifier is not None else e
