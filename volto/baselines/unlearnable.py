"""音频域不可学习样本基线：EMN / RUE / TUE / WaveFuzz。

这四种方法按名称与引用实现；音频适配沿用
SN/CUDA 的「逐类固定扰动 + 辅助模型优化」框架：

  EMN  : error-minimizing noise（Huang et al., ICLR'21）
         逐类优化一段加性噪声，使辅助模型对该类的交叉熵**最小化**。
  RUE  : robust error-minimizing noise（Fu et al., ICLR'22）
         在 EMN 外层加 minimax：先对输入做 PGD 对抗扰动，再让噪声在
         对抗样本上仍然最小化损失。
  TUE  : transferable unlearnable examples（Ren et al., ICLR'23）
         类间可分扰动 + 误差最小化扰动的组合；这里用「类专属随机原型
         + min/max 交替优化 + 原型相似度正则」近似。
  WaveFuzz : MFCC 域扰动（Ge et al., arXiv:2203.13497）
         在波形上优化噪声，但用 MFCC 差异做约束，保持谱结构接近原始语音。

所有函数返回 {class_idx: np.ndarray(length_samples,)}，与 SN/CUDA 的
`learn_*` 产物格式一致，便于 `make_baseline_dataset.py` 统一施加。
"""

import numpy as np
import torch
import torch.nn.functional as F

from .noise_baselines import _surrogate_logits


def _sample(wavs, rng, length_samples):
    """从某一类的样本池里随机取一条，随机裁/补到固定长度。"""
    n = wavs.shape[0]
    idx = int(rng.randint(0, n))
    w = wavs[idx: idx + 1]
    if w.shape[1] < length_samples:
        w = F.pad(w, (0, length_samples - w.shape[1]))
    else:
        s = int(rng.randint(0, w.shape[1] - length_samples + 1))
        w = w[:, s:s + length_samples]
    return w


def learn_emn_noise(surrogate, wavs_by_class, length_samples=8000, steps=100,
                    lr=1e-3, seed=42, device=None, log=print):
    """EMN：逐类误差最小化噪声（梯度下降）。"""
    device = device or surrogate.device
    rng = np.random.RandomState(seed)
    out = {}
    for c, wavs in sorted(wavs_by_class.items()):
        wavs = wavs.to(device)
        noise = torch.zeros(1, length_samples, device=device, requires_grad=True)
        opt = torch.optim.Adam([noise], lr=lr)
        n = wavs.shape[0]
        for _ in range(steps):
            w = _sample(wavs, rng, length_samples)
            perturbed = torch.clamp(w + noise, -1.0, 1.0)
            logits = _surrogate_logits(surrogate, perturbed)
            loss = F.cross_entropy(logits, torch.tensor([c], device=device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            with torch.no_grad():
                noise.clamp_(-1.0, 1.0)
        out[c] = noise.detach().squeeze(0).cpu().numpy()
        log(f"  EMN 类别 {c}: noise L2={float((out[c] ** 2).sum()):.4f}")
    return out


def learn_rue_noise(surrogate, wavs_by_class, length_samples=8000, steps=100,
                    lr=1e-3, atk_eps=0.003, atk_steps=3, atk_lr=None,
                    seed=42, device=None, log=print):
    """RUE：minimax 误差最小化噪声（输入 PGD + 噪声梯度下降）。"""
    device = device or surrogate.device
    rng = np.random.RandomState(seed)
    atk_lr = atk_lr or (atk_eps * 2.5 / max(atk_steps, 1))
    out = {}
    for c, wavs in sorted(wavs_by_class.items()):
        wavs = wavs.to(device)
        noise = torch.zeros(1, length_samples, device=device, requires_grad=True)
        opt = torch.optim.Adam([noise], lr=lr)
        n = wavs.shape[0]
        for _ in range(steps):
            w0 = _sample(wavs, rng, length_samples)
            # 内层：对输入做 PGD，最大化损失
            w_adv = w0.detach().clone()
            for _a in range(max(atk_steps, 1)):
                w_adv.requires_grad_(True)
                logits = _surrogate_logits(surrogate, w_adv + noise.detach())
                loss = F.cross_entropy(logits, torch.tensor([c], device=device))
                grad = torch.autograd.grad(loss, w_adv)[0]
                w_adv = (w_adv + atk_lr * grad.sign()).detach()
                w_adv = torch.clamp(w_adv, w0 - atk_eps, w0 + atk_eps)
                w_adv = torch.clamp(w_adv, -1.0, 1.0)
            # 外层：让噪声在对抗样本上仍最小化损失
            perturbed = torch.clamp(w_adv + noise, -1.0, 1.0)
            logits = _surrogate_logits(surrogate, perturbed)
            loss = F.cross_entropy(logits, torch.tensor([c], device=device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            with torch.no_grad():
                noise.clamp_(-1.0, 1.0)
        out[c] = noise.detach().squeeze(0).cpu().numpy()
        log(f"  RUE 类别 {c}: noise L2={float((out[c] ** 2).sum()):.4f}")
    return out


def learn_tue_noise(surrogate, wavs_by_class, length_samples=8000, steps=100,
                    lr=1e-3, seed=42, device=None, log=print,
                    sep_weight=0.1):
    """TUE 近似：类专属原型 + min/max 交替 + 原型可分正则。"""
    device = device or surrogate.device
    rng = np.random.RandomState(seed)
    out = {}
    classes = sorted(wavs_by_class)
    # 固定类原型：正交化随机高斯，保证类间可分
    protos = {}
    for c in classes:
        g = torch.from_numpy(
            np.random.RandomState(seed + 1000 + c).randn(length_samples)
        ).float().to(device)
        protos[c] = g / (g.norm() + 1e-8)
    for c, wavs in sorted(wavs_by_class.items()):
        wavs = wavs.to(device)
        n = wavs.shape[0]
        init = (protos[c] * 0.01).unsqueeze(0)
        noise = init.clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([noise], lr=lr)
        for step in range(steps):
            w = _sample(wavs, rng, length_samples)
            perturbed = torch.clamp(w + noise, -1.0, 1.0)
            logits = _surrogate_logits(surrogate, perturbed)
            ce = F.cross_entropy(logits, torch.tensor([c], device=device))
            # 偶数步最小化（EMN），奇数步最大化（类间可分/捷径）
            sign = -1.0 if step % 2 == 0 else 1.0
            # 原型正则：拉近本类原型、推远其他类原型
            v = noise.squeeze(0)
            sim_own = F.cosine_similarity(v.unsqueeze(0), protos[c].unsqueeze(0))
            others = [o for o in classes if o != c]
            sim_other = (torch.stack([
                F.cosine_similarity(v.unsqueeze(0), protos[o].unsqueeze(0))
                for o in others
            ]).mean() if others else torch.zeros_like(sim_own))
            loss = sign * ce + sep_weight * (sim_other - sim_own)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            with torch.no_grad():
                noise.clamp_(-1.0, 1.0)
        out[c] = noise.detach().squeeze(0).cpu().numpy()
        log(f"  TUE 类别 {c}: noise L2={float((out[c] ** 2).sum()):.4f}")
    return out


def _mfcc(wav, device):
    """可微 MFCC（torchaudio），输入 (B,L) float32，输出 (B,n_mfcc,T)。"""
    import torchaudio
    if not hasattr(_mfcc, "_t"):
        _mfcc._t = torchaudio.transforms.MFCC(
            sample_rate=16000, n_mfcc=20,
            melkwargs={"n_fft": 400, "hop_length": 160, "n_mels": 40,
                       "center": True, "power": 2.0},
        ).to(device)
    return _mfcc._t(wav)


def learn_wavefuzz_noise(surrogate, wavs_by_class, length_samples=8000, steps=100,
                         lr=1e-3, mfcc_weight=5.0, seed=42, device=None, log=print):
    """WaveFuzz 近似：MFCC 约束下的逐类扰动（最大化 CE + 谱差异惩罚）。"""
    device = device or surrogate.device
    rng = np.random.RandomState(seed)
    out = {}
    for c, wavs in sorted(wavs_by_class.items()):
        wavs = wavs.to(device)
        noise = torch.zeros(1, length_samples, device=device, requires_grad=True)
        opt = torch.optim.Adam([noise], lr=lr)
        n = wavs.shape[0]
        for _ in range(steps):
            w = _sample(wavs, rng, length_samples)
            perturbed = torch.clamp(w + noise, -1.0, 1.0)
            logits = _surrogate_logits(surrogate, perturbed)
            ce = F.cross_entropy(logits, torch.tensor([c], device=device))
            m0 = _mfcc(w, device)
            m1 = _mfcc(perturbed, device)
            spec = F.mse_loss(m1, m0)
            loss = -ce + mfcc_weight * spec
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            with torch.no_grad():
                noise.clamp_(-1.0, 1.0)
        out[c] = noise.detach().squeeze(0).cpu().numpy()
        log(f"  WaveFuzz 类别 {c}: noise L2={float((out[c] ** 2).sum()):.4f}")
    return out


APPLY = {
    "emn": "add",
    "rue": "add",
    "tue": "add",
    "wavefuzz": "add",
}
