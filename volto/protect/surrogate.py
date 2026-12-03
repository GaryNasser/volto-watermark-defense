"""辅助说话人模型（Stage 1 用的 f）。

论文用「预训练 i-vector 模型 [57]」作为与评测模型完全独立的辅助系统。
辅助模型用架构不同的 ResNetSE，
在 clean 训练集上训练，全程不接触受保护数据 —— 满足"辅助模型独立于被攻击模型"的要求。

相似度口径：余弦相似度；论文的判定阈值为 0.6（识别）/ 0.3（ACO 终止）。
"""

import numpy as np
import torch

from ..data.feats import DEFAULT_FBANK, fbank_batch
from ..embed import load_model


class SurrogateSpeakerModel:
    """封装：波形 -> embedding -> 与参考波形的余弦相似度。

    cmvn: (mean, std) —— 训练辅助模型时用的 CMVN 统计量。与训练口径一致，
    相似度阈值（0.6 / 0.3）才有意义。
    """

    def __init__(self, ckpt_path, device=None, sample_rate=16000, cmvn=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.ckpt = load_model(ckpt_path, self.device)
        self.model.eval()
        self.sample_rate = sample_rate
        self.fbank_kw = dict(DEFAULT_FBANK)
        self.fbank_kw["sample_frequency"] = sample_rate
        self.mean = self.std = None
        if cmvn is not None:
            mean, std = cmvn
            if mean is not None and std is not None:
                self.mean = torch.as_tensor(np.asarray(mean, dtype=np.float32),
                                            device=self.device)
                self.std = torch.as_tensor(np.asarray(std, dtype=np.float32),
                                           device=self.device)

    @torch.no_grad()
    def embed(self, wavs: torch.Tensor) -> torch.Tensor:
        """wavs: (B, L) float32 -> (B, D) embedding（L2 归一化）。

        同一 batch 里各条波形长度可能不同：Fbank 按 snip_edges 逐条算帧数，
        短波形补零到最长，池化时用 lengths 掩码排除 padding 帧。
        """
        wavs = wavs.to(self.device)
        if wavs.dim() == 1:
            wavs = wavs.unsqueeze(0)
        lengths = self._frame_lengths(wavs)
        fb = fbank_batch(wavs, **self.fbank_kw)
        if self.mean is not None:
            fb = (fb - self.mean) / self.std
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.device.type == "cuda"):
            e = self.model.embed(fb, lengths)
        e = e.float()
        return torch.nn.functional.normalize(e, dim=1)

    def _frame_lengths(self, wavs: torch.Tensor) -> torch.Tensor:
        """按 Kaldi 的 snip_edges 口径算每条波形的有效帧数。"""
        sr = self.fbank_kw.get("sample_frequency", 16000)
        win = int(sr * self.fbank_kw.get("frame_length", 25.0) * 0.001)
        shift = int(sr * self.fbank_kw.get("frame_shift", 10.0) * 0.001)
        lens = wavs.shape[1]
        return torch.full((wavs.shape[0],), max(0, (lens - win) // shift + 1),
                          dtype=torch.long, device=wavs.device)

    @torch.no_grad()
    def similarity_to(self, wavs: torch.Tensor, ref_emb: torch.Tensor) -> torch.Tensor:
        """wavs: (B, L)；ref_emb: (D,) 参考 embedding -> (B,) 余弦相似度。"""
        e = self.embed(wavs)
        ref = ref_emb.to(self.device).float().unsqueeze(0)
        ref = torch.nn.functional.normalize(ref, dim=1)
        return (e * ref).sum(dim=1)

    @torch.no_grad()
    def similarity_batch(self, wavs_a: torch.Tensor, wavs_b: torch.Tensor) -> torch.Tensor:
        """两批波形之间的余弦相似度（逐行配对）。"""
        ea, eb = self.embed(wavs_a), self.embed(wavs_b)
        return (ea * eb).sum(dim=1)


def load_reference_embedding(surrogate: SurrogateSpeakerModel, wav: torch.Tensor) -> torch.Tensor:
    """参考（注册）样本的 embedding。"""
    return surrogate.embed(wav.unsqueeze(0))[0]


def load_cmvn_from_feat_dir(feat_dir):
    """从预计算特征库读 CMVN 统计量（辅助模型用与训练一致的归一化）。"""
    from pathlib import Path

    from ..data.feats import FeatureStore
    store = FeatureStore(Path(feat_dir).expanduser())
    mean, std = store.load_cmvn()
    if mean is None:
        print(f"[warn] {feat_dir} 里没有 cmvn.npz，辅助模型将不做归一化")
    return mean, std
