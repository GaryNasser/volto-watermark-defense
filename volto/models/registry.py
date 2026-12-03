"""模型注册表：按名字构建说话人识别模型。

包含评测模型 TDNN / ECAPA-TDNN / ResNetSE，以及 Stage 1 用的 LSTM-SV。
"""

import torch.nn as nn

from .campplus import CAMPPlus
from .ecapa import ECAPA_TDNN
from .eres2net import ERes2Net
from .lstm_sv import LSTMSV
from .res2net import Res2Net
from .resnetse import ResNetSE
from .tdnn import TDNN

MODELS = {
    "tdnn": TDNN,              # 评测模型
    "ecapa": ECAPA_TDNN,       # 评测模型
    "resnetse": ResNetSE,      # 第二阶段评测模型
    "res2net": Res2Net,        # 评测模型
    "eres2net": ERes2Net,      # 评测模型
    "campplus": CAMPPlus,      # 评测模型
    "lstm_sv": LSTMSV,         # Stage 1 的辅助模型（架构族与评测模型不同）
}


def build_model(name, num_mel_bins=80, num_classes=None, **kwargs):
    if name not in MODELS:
        raise KeyError(f"未知模型 {name}，可选：{list(MODELS)}")
    return MODELS[name](num_mel_bins=num_mel_bins, num_classes=num_classes, **kwargs)


def num_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
