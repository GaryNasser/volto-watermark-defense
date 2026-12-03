"""ECAPA-TDNN 说话人识别模型。

结构（WeSpeaker / 3D-Speaker 口径）：
    Conv1d(F,512,k=5) + BN + ReLU
    -> 3 x SE-Res2Block, dilation (2,3,4)
    -> Attentive Statistics Pooling -> 1024
    -> FC(192) + BN + ReLU + Dropout -> FC(num_classes)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .pooling import frame_mask, masked_softmax


class SEBlock(nn.Module):
    """Squeeze-and-Excitation（通道注意力）。"""

    def __init__(self, channels, se_channels=128):
        super().__init__()
        self.fc1 = nn.Conv1d(channels, se_channels, 1)
        self.fc2 = nn.Conv1d(se_channels, channels, 1)

    def forward(self, x):  # (B, C, T)
        s = x.mean(dim=2, keepdim=True)
        s = torch.relu(self.fc1(s))
        s = torch.sigmoid(self.fc2(s))
        return x * s


class Res2Block(nn.Module):
    def __init__(self, in_ch, out_ch, dilation=1, se_channels=128, bottleneck=128):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, bottleneck, 1)
        self.bn1 = nn.BatchNorm1d(bottleneck)
        self.conv2 = nn.Conv1d(bottleneck, bottleneck, 3,
                               dilation=dilation, padding=dilation,
                               groups=bottleneck // 8)
        self.bn2 = nn.BatchNorm1d(bottleneck)
        self.conv3 = nn.Conv1d(bottleneck, out_ch, 1)
        self.bn3 = nn.BatchNorm1d(out_ch)
        self.shortcut = nn.Conv1d(in_ch, out_ch, 1)
        self.bn_short = nn.BatchNorm1d(out_ch)
        self.se = SEBlock(out_ch, se_channels)

    def forward(self, x):
        residual = self.bn_short(self.shortcut(x))
        y = F.relu(self.bn1(self.conv1(x)))
        y = F.relu(self.bn2(self.conv2(y)))
        y = self.bn3(self.conv3(y))
        y = F.relu(residual + y)
        return self.se(y)


class AttentiveStatsPool(nn.Module):
    def __init__(self, in_ch, attention_channels=128, global_context=True):
        super().__init__()
        self.global_context = global_context
        conv_in = in_ch * (3 if global_context else 2)
        self.attn = nn.Conv1d(conv_in, attention_channels, 1)
        self.attn2 = nn.Conv1d(attention_channels, in_ch, 1)

    def forward(self, x, lengths=None):  # (B, C, T)
        if self.global_context:
            if lengths is not None:
                mask = frame_mask(lengths, x.shape[2], x.dtype)
                g = ((x * mask).sum(dim=2, keepdim=True)
                     / mask.sum(dim=2, keepdim=True).clamp(min=1.0)).expand(-1, -1, x.size(2))
            else:
                g = x.mean(dim=2, keepdim=True).expand(-1, -1, x.size(2))
            att_in = torch.cat([x, g, x * g], dim=1)
        else:
            att_in = torch.cat([x, x * x], dim=1)
        alpha = torch.sigmoid(self.attn2(self.attn(att_in)))
        if lengths is not None:
            # padding 帧不参与注意力加权，避免稀释有效帧。
            mask = frame_mask(lengths, x.shape[2], x.dtype)
            alpha = alpha * mask
        # 注意力权重归一化到和为 1。训练（不传 lengths）和评测（传 lengths）
        # 两条路径都做：训练时 pooled 是「帧数 × 特征均值」的量级，评测时只有
        # 「特征均值」的量级；不归一化会让 eval 模式下的 BN 和分类头失配
        # （embedding 退化成常数，分类头只输出一个类别）。
        alpha = alpha / alpha.sum(dim=2, keepdim=True).clamp(min=1e-7)
        mean = torch.sum(x * alpha, dim=2)
        var = torch.sum(alpha * (x ** 2), dim=2) - mean ** 2
        std = torch.sqrt(torch.clamp(var, min=1e-7))
        return torch.cat([mean, std], dim=1)


class ECAPA_TDNN(nn.Module):
    def __init__(self, num_mel_bins=80, num_classes=None, embedding_size=192,
                 se_channels=128, dropout=0.1):
        super().__init__()
        self.conv = nn.Conv1d(num_mel_bins, 512, 5, padding=2)
        self.bn = nn.BatchNorm1d(512)
        self.blocks = nn.ModuleList([
            Res2Block(512, 512, 2, se_channels),
            Res2Block(512, 512, 3, se_channels),
            Res2Block(512, 512, 4, se_channels),
        ])
        self.pool = AttentiveStatsPool(512)
        self.fc = nn.Linear(1024, embedding_size)
        self.bn_fc = nn.BatchNorm1d(embedding_size)
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(embedding_size, num_classes) if num_classes else None

    def embed(self, feats, lengths=None):  # (B, T, F)
        x = feats.transpose(1, 2)
        x = F.relu(self.bn(self.conv(x)))
        for blk in self.blocks:
            x = blk(x)
        x = self.pool(x, lengths)
        x = F.relu(self.bn_fc(self.fc(x)))
        return self.drop(x)

    def forward(self, feats, lengths=None):
        e = self.embed(feats, lengths)
        if self.classifier is None:
            return e
        return self.classifier(e)
