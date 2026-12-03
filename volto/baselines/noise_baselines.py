"""基线方法：SN（availability attack / 捷径噪声）与 CUDA（卷积式不可学习样本）。

论文对应：
  SN   = [17] Yu et al., "Availability attacks create shortcuts" (KDD'21)
         —— 逐类优化"误差最大化"噪声并叠加；
  CUDA = [16] Sadasivan et al., "CUDA: Convolution-based unlearnable datasets" (CVPR'21)
         —— 逐类优化卷积核并卷积到输入上。

音频域适配：
  * 两者都作用在**时域波形**上（CUDA 原版作用在输入图像上）；
  * SN 的噪声是固定长度（默认 0.5 s）的加性片段，固定放在波形起始处，
    逐类优化使辅助模型对该类的交叉熵最大；
  * CUDA 的卷积核是逐类 FIR 滤波器（默认 51 抽头），逐类优化使辅助模型
    对该类的 logit 最大（CUDA 原版是"误差最小化"）。
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.feats import DEFAULT_FBANK


class _RnnTrainMode:
    """让辅助模型在「eval 语义」下支持反向传播。

    cuDNN 的 RNN backward 只在 training mode 下才有实现
    （报 "cudnn RNN backward can only be called in training mode"），
    但辅助模型保持 eval 语义：BN 用 running stats、dropout 关闭。
    所以只把 RNN 层单独切到 train，其余层不动。
    """

    def __init__(self, model):
        self.rnns = [m for m in model.modules()
                     if isinstance(m, (nn.LSTM, nn.GRU, nn.RNN))]

    def __enter__(self):
        for m in self.rnns:
            m.train()
        return self

    def __exit__(self, *exc):
        for m in self.rnns:
            m.eval()
        return False


def _fbank(wav: torch.Tensor) -> torch.Tensor:
    """可微的批量 Fbank（与训练口径一致）。"""
    from ..data.feats import fbank_batch
    return fbank_batch(wav, **DEFAULT_FBANK)


def _surrogate_logits(surrogate, wav: torch.Tensor) -> torch.Tensor:
    fb = _fbank(wav)
    if surrogate.mean is not None:
        fb = (fb - surrogate.mean) / surrogate.std
    lengths = surrogate._frame_lengths(wav)
    with _RnnTrainMode(surrogate.model):
        with torch.autocast("cuda", dtype=torch.float16, enabled=wav.device.type == "cuda"):
            emb = surrogate.model.embed(fb, lengths)
        # 用分类头把 embedding 映射到类别 logits（辅助模型是带分类头的说话人模型）。
        # 分类头在 autocast 之外用 fp32 跑：emb 是 fp16，而分类头权重是 fp32，
        # 直接相乘会报 "mat1 and mat2 must have the same dtype"。
        logits = surrogate.model.classifier(emb.float())
    return logits.float()


def learn_error_max_noise(surrogate, wavs_by_class, length_samples=8000,
                          steps=100, lr=1e-3, seed=42, device=None, log=print):
    """逐类学习"误差最大化"噪声片段。wavs_by_class: {class_idx: (N, L) tensor}"""
    device = device or surrogate.device
    rng = np.random.RandomState(seed)
    out = {}
    for c, wavs in sorted(wavs_by_class.items()):
        wavs = wavs.to(device)
        noise = torch.zeros(1, length_samples, device=device, requires_grad=True)
        opt = torch.optim.Adam([noise], lr=lr)
        n = wavs.shape[0]
        for step in range(steps):
            idx = int(rng.randint(0, n))
            w = wavs[idx: idx + 1]
            if w.shape[1] < length_samples:
                w = F.pad(w, (0, length_samples - w.shape[1]))
            else:
                s = int(rng.randint(0, w.shape[1] - length_samples + 1))
                w = w[:, s:s + length_samples]
            perturbed = torch.clamp(w + noise, -1.0, 1.0)
            logits = _surrogate_logits(surrogate, perturbed)
            loss = F.cross_entropy(logits, torch.tensor([c], device=device))
            opt.zero_grad(set_to_none=True)
            (-loss).backward()          # 梯度上升：最大化损失
            opt.step()
            with torch.no_grad():
                noise.clamp_(-1.0, 1.0)
        out[c] = noise.detach().squeeze(0).cpu().numpy()
        log(f"  SN 类别 {c}: 噪声能量 {float((out[c] ** 2).sum()):.4f}")
    return out


def apply_sn(wav: np.ndarray, noise: np.ndarray, position="start", scale=1.0) -> np.ndarray:
    """把逐类噪声片段叠加到波形上。"""
    out = np.asarray(wav, dtype=np.float32).copy()
    n = min(len(noise), len(out))
    pos = 0 if position == "start" else (len(out) - n) // 2
    out[pos:pos + n] += noise[:n] * scale
    return np.clip(out, -1.0, 1.0)


def learn_cuda_filters(surrogate, wavs_by_class, taps=51, steps=100, lr=1e-2,
                       seed=42, device=None, log=print, objective="min", bound=0.2):
    """逐类学习 FIR 卷积核（CUDA 音频适配）。

    objective: "min" = 原始 CUDA 的**误差最小化**（让辅助模型在卷积后仍能分对，
               训练时模型就会学到"卷积捷径"，原论文的做法）；
               "max" = 误差最大化（与 SN 同一口径）。

    卷积核参数化为「恒等 + 有界偏移」：kernel = delta + bound * tanh(raw)。
    原始 CUDA 用 Dirac delta 初始化卷积核，正是为了保证扰动足够小；
    这里再加一层幅值上界，避免优化把核推离恒等、把波形整体破坏
    （那样退化就分不清是"学捷径"还是"音频被毁"）。
    """
    device = device or surrogate.device
    rng = np.random.RandomState(seed)
    out = {}
    for c, wavs in sorted(wavs_by_class.items()):
        wavs = wavs.to(device)
        base = torch.zeros(1, 1, taps, device=device)
        base[:, :, -1] = 1.0                      # 因果卷积：最后一个抽头对应当前样本
        # 只学"偏离恒等"的部分；先 detach 再 requires_grad_，
        # 否则乘出来的张量是非叶子，Adam 会报 "can't optimize a non-leaf Tensor"。
        raw = (torch.randn(1, 1, taps, device=device) * 0.01).detach().requires_grad_(True)
        opt = torch.optim.Adam([raw], lr=lr)
        n = wavs.shape[0]
        kernel = base + bound * torch.tanh(raw)
        for step in range(steps):
            idx = int(rng.randint(0, n))
            w = wavs[idx: idx + 1]
            L = w.shape[1]
            if L < taps:
                w = F.pad(w, (0, taps - L))
                L = taps
            # 因果卷积（与图像 CUDA 的"卷积+裁剪"对应）
            y = F.conv1d(F.pad(w, (taps - 1, 0)), kernel).clamp(-1.0, 1.0)
            logits = _surrogate_logits(surrogate, y)
            loss = F.cross_entropy(logits, torch.tensor([c], device=device))
            opt.zero_grad(set_to_none=True)
            if objective == "max":
                (-loss).backward()      # 梯度上升：最大化误差
            else:
                loss.backward()         # 梯度下降：最小化误差（原始 CUDA）
            opt.step()
            with torch.no_grad():
                kernel = base + bound * torch.tanh(raw)
        out[c] = kernel.detach().squeeze().cpu().numpy()
        log(f"  CUDA 类别 {c}: 核范数 {float(np.linalg.norm(out[c])):.4f} "
            f"偏移量 {float(np.linalg.norm(out[c] - base.squeeze().cpu().numpy())):.4f}")
    return out


def apply_cuda(wav: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """用逐类 FIR 核卷积波形（因果卷积，与训练时一致）。"""
    import torch.nn.functional as FF
    x = torch.from_numpy(np.asarray(wav, dtype=np.float32)).unsqueeze(0)
    k = torch.from_numpy(np.asarray(kernel, dtype=np.float32)).reshape(1, 1, -1)
    y = FF.conv1d(FF.pad(x, (k.shape[-1] - 1, 0)), k).squeeze(0)
    return np.clip(y.numpy(), -1.0, 1.0)
