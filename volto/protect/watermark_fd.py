"""Volto*：频域说话人无关水印（Algorithm 2, Option B / Fig.3）。

论文结构：
  U  = 傅里叶变换（本文用 STFT），Z = 逆变换
  G  = U-Net 生成器：输入 U(tw)（时域水印的频域表示），输出频域扰动
  D  = U-Net 判别器：从受保护频域里还原出时域水印

  spec = U(x̂) ⊕ G(tw)          （式 7/8 中的残差相加）
  x̃   = Z(spec)

  G 的目标： arg min L(Z(U(x̂) ⊕ G(tw)), x)      (式 7，时域相似)
             arg min L(U(x̂) ⊕ G(tw), T(x))      (式 8，频域相似)
  D 的目标： arg min L(D(Z(U(x̂) ⊕ G(tw))), tw)   (式 9，水印还原)

实现约定：
  * 式 8 的 T(x) 取为 U(x)（原始音频频谱）；
  * D 工作在频域（U-Net 输出复数谱），末端接 iFFT 得到时域水印估计，
    即 Z 位于判别器末端（与论文正文描述一致；式 9 的书写顺序是 D(Z(·))，二者等价层次不同）；
  * 式 7/8 只约束"贴近原音频"，其平凡解是 G≡0（没有水印），
    因此 G 的目标里额外加入水印还原项（论文式 9 的同一项），水印才能被嵌入。
"""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .stft import istft, stft
from .watermark_td import class_trigger_pattern, trigger_position


def double_conv(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
        nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
    )


class UNet2D(nn.Module):
    def __init__(self, in_ch=2, out_ch=2, base=32, depth=4):
        super().__init__()
        self.inc = double_conv(in_ch, base)
        self.pools = nn.ModuleList()
        self.downs = nn.ModuleList()
        ch = base
        for _ in range(depth):
            self.pools.append(nn.MaxPool2d(2))
            self.downs.append(double_conv(ch, ch * 2))
            ch *= 2
        self.upconvs = nn.ModuleList()
        self.ups = nn.ModuleList()
        for _ in range(depth):
            self.upconvs.append(nn.ConvTranspose2d(ch, ch // 2, 2, stride=2))
            self.ups.append(double_conv(ch, ch // 2))
            ch //= 2
        self.outc = nn.Conv2d(ch, out_ch, 1)

    def forward(self, x):
        in_h, in_w = x.shape[-2], x.shape[-1]
        skips = [self.inc(x)]
        for pool, down in zip(self.pools, self.downs):
            skips.append(down(pool(skips[-1])))
        x = skips[-1]
        for i, (uc, up) in enumerate(zip(self.upconvs, self.ups)):
            x = uc(x)
            skip = skips[-2 - i]
            if skip.shape[-2:] != x.shape[-2:]:
                skip = skip[..., : x.shape[-2], : x.shape[-1]]
            x = up(torch.cat([skip, x], dim=1))
        out = self.outc(x)
        # 4 次 2× 下采样 + 上采样回不到原始尺寸（257×101 -> 256×96），
        # 而扰动场和 STFT 谱逐点对齐，所以这里把输出拉回输入尺寸。
        if out.shape[-2:] != (in_h, in_w):
            out = F.interpolate(out, size=(in_h, in_w), mode="nearest")
        return out


@dataclass
class VoltoStarConfig:
    n_fft: int = 512
    win_length: int = 400
    hop_length: int = 160
    channels: int = 2
    hidden: int = 32
    depth: int = 4
    perturb_scale: float = 0.05
    watermark_snr_db: float = 7.91
    snr_floor_db: float = 10.0
    max_scale: float = 50.0
    lambda_time: float = 1.0
    lambda_freq: float = 1.0
    lambda_wm: float = 1.0
    lr_g: float = 1e-4
    lr_d: float = 1e-4
    epochs: int = 200
    batch_size: int = 16
    crop_seconds: float = 4.0
    trigger_seconds: float = 0.1


def to_complex(rep: torch.Tensor) -> torch.Tensor:
    """(B,2,F,T) -> (B,F,T) 复数。"""
    return torch.complex(rep[:, 0], rep[:, 1])


def to_real(cplx: torch.Tensor) -> torch.Tensor:
    return torch.stack([cplx.real, cplx.imag], dim=1)


def build_trigger_canvas(length: int, speaker_index: int, n_speakers: int,
                         sample_rate: int, trigger_seconds: float,
                         rng: np.random.RandomState,
                         window_len: int | None = None) -> np.ndarray:
    """全长的时域水印画布：只有触发位置有 Gaussian 噪声。

    噪声图案是**说话人专属的固定图案**（见 watermark_td.class_trigger_pattern）：
    论文用「backdoor-based embedding」注入 class-specific 水印，生成器 G 学的
    就是「把这个类别的图案嵌进去」，所以同一说话人的画布图案一致。

    window_len 不为 None 时用「窗口锚定」触发位置。
    """
    canvas = np.zeros(length, dtype=np.float32)
    tlen = min(int(trigger_seconds * sample_rate), length)
    pos = trigger_position(length, speaker_index, n_speakers, tlen, window_len)
    pat = class_trigger_pattern(speaker_index, tlen)
    m = min(tlen, length - pos)
    if m > 0:
        canvas[pos:pos + m] = pat[:m]
    return canvas


class VoltoStar:
    def __init__(self, cfg: VoltoStarConfig, device=None):
        self.cfg = cfg
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.G = UNet2D(2, 2, cfg.hidden, cfg.depth).to(self.device)
        self.D = UNet2D(2, 2, cfg.hidden, cfg.depth).to(self.device)
        self.opt_g = torch.optim.Adam(self.G.parameters(), lr=cfg.lr_g)
        self.opt_d = torch.optim.Adam(self.D.parameters(), lr=cfg.lr_d)

    # ---------- 工具 ----------
    def _stft(self, wav):
        return stft(wav, self.cfg.n_fft, self.cfg.hop_length, self.cfg.win_length)

    def _istft(self, spec, length):
        return istft(spec, length, self.cfg.n_fft, self.cfg.hop_length, self.cfg.win_length)

    def embed(self, wav: torch.Tensor, canvas: torch.Tensor, snr_db=None):
        """给单条音频嵌入频域水印。wav/canvas: (L,) -> (L,) 受保护波形。

        snr_db 可覆盖配置里的水印 SNR（音质不达标时用来缩小扰动幅度）。
        """
        return self.embed_batch(wav.unsqueeze(0), canvas.unsqueeze(0), snr_db=snr_db)[0]

    def _perturb(self, wav: torch.Tensor, canvas: torch.Tensor,
                 canvas_spec: torch.Tensor, shape, snr_db=None) -> torch.Tensor:
        """G 生成的频域扰动。

        1) 尺寸对齐到目标谱 shape=(F,T)；
        2) 幅度标定：**整条音频**口径的 SNR（与 Volto+、论文 Table II 的 SNR 列
           一致）：扰动总功率 = 信号总功率 / 10^(snr/10)。
           标定在时域做（iSTFT -> 缩放 -> STFT），因为同一组窗/跳参数下
           STFT(iSTFT(.)) = I，这样「频域残差相加」的形式保持不变，
           而水印强度固定可控。
           不做标定的话，扰动幅度完全由生成器自由决定，要么近乎为 0
           （水印解不出来），要么大到音质不达标。

           归一化时把 G 的输出先归一化到单位功率再乘目标幅度：这样 G 只学
           「形状」（能量往触发段集中），总能量由标定公式固定，
           也避免了 G 输出变大时 scale 变小导致的梯度消失。
        """
        pert = self.G(to_real(canvas_spec))
        if tuple(pert.shape[-2:]) != tuple(shape):
            pert = F.interpolate(pert, size=tuple(shape), mode="nearest")
        pert = to_complex(pert)
        snr = self.cfg.watermark_snr_db if snr_db is None else snr_db
        if snr is None:
            return pert * self.cfg.perturb_scale
        L = wav.shape[-1]
        pt = self._istft(pert, L)                       # (B, L)
        # 归一化 + 标定系数要「脱梯度」：scale = sqrt(target / p_in) 对 p_in 的
        # 导数含 p_in^{-3/2}，生成器一旦把触发段能量压到 0 就会产生 inf 梯度，
        # 训练到第 8 轮时 loss 开始变成 NaN。脱梯度后 scale 只当作常数幅度系数，
        # 梯度只走形状（方向），幅度由标定公式自行调整。
        with torch.no_grad():
            p_tot = pt.detach().pow(2).sum(-1, keepdim=True)
            sig_tot = wav.pow(2).sum(-1, keepdim=True)
            target = sig_tot / (10 ** (snr / 10.0))
            norm = torch.sqrt(p_tot.clamp(min=1e-10))
            scale = torch.sqrt(target).clamp(min=0.0, max=self.cfg.max_scale)
        pert = self._stft((pt / norm) * scale)
        return pert

    def embed_batch(self, wav: torch.Tensor, canvas: torch.Tensor, snr_db=None):
        """wav: (B,L)，canvas: (B,L) 时域水印画布 -> 受保护波形 (B,L)。"""
        L = wav.shape[-1]
        X = self._stft(wav)
        C = self._stft(canvas)
        pert = self._perturb(wav, canvas, C, X.shape[-2:], snr_db=snr_db)
        spec = X + pert
        return torch.clamp(self._istft(spec, L), -1.0, 1.0)

    def recover(self, wav: torch.Tensor) -> torch.Tensor:
        """D 从受保护波形还原水印估计。

        wav: (L,) 或 (B, L)；D 是 U-Net，输入是 (B, 2, F, T)，
        所以单条输入要先补一个 batch 维。
        """
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        spec = self._stft(wav)
        est = self._istft(to_complex(self.D(to_real(spec))), wav.shape[-1])
        return est[0] if wav.shape[0] == 1 and est.dim() == 2 else est

    # ---------- 训练 ----------
    def _wm_loss(self, est, canvas):
        """水印还原损失（论文式 9）。

        只在**触发段**上计算：画布是 0.1 s 的高斯突发 + 全长度的 0，
        若对整条波形做 L1，99% 的目标是 0，D 只要输出 0 就能把损失降到最低
        （水印相对还原误差 100%，等于没学）。
        这里用画布的非零支撑做掩码，让 D 实际把突发还原出来。
        """
        mask = (canvas != 0).to(est.dtype)
        denom = mask.sum().clamp(min=1.0)
        return ((est - canvas).abs() * mask).sum() / denom

    def train_step(self, wav, canvas, target_wav):
        """一次参数更新。wav: (B,L) stage-1 音频；canvas: (B,L) 水印画布；
        target_wav: (B,L) 损失目标（默认取 stage-1 音频 x̂，见 train_volto_star.py）。"""
        L = wav.shape[-1]
        X = self._stft(wav)
        Xt = self._stft(target_wav)
        C = self._stft(canvas)

        # ---- D ----
        self.opt_d.zero_grad(set_to_none=True)
        with torch.no_grad():
            pert = self._perturb(wav, canvas, C, X.shape[-2:])
            spec = X + pert
        est = self._istft(to_complex(self.D(to_real(spec))), L)
        loss_d = self._wm_loss(est, canvas)
        if torch.isfinite(loss_d):
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(self.D.parameters(), 5.0)
            self.opt_d.step()

        # ---- G ----
        self.opt_g.zero_grad(set_to_none=True)
        pert = self._perturb(wav, canvas, C, X.shape[-2:])
        spec = X + pert
        out = self._istft(spec, L)
        loss_time = F.mse_loss(out, target_wav)
        loss_freq = F.l1_loss(spec, Xt)
        est = self._istft(to_complex(self.D(to_real(spec))), L)
        loss_wm = self._wm_loss(est, canvas)
        loss_g = (self.cfg.lambda_time * loss_time
                  + self.cfg.lambda_freq * loss_freq
                  + self.cfg.lambda_wm * loss_wm)
        # 兜底：出现非有限损失就跳过这一步，避免把 NaN 权重存进 last.pt
        if torch.isfinite(loss_g):
            loss_g.backward()
            torch.nn.utils.clip_grad_norm_(self.G.parameters(), 5.0)
            self.opt_g.step()
        return {"loss_d": loss_d.item(), "loss_g": loss_g.item(),
                "loss_time": loss_time.item(), "loss_freq": loss_freq.item(),
                "loss_wm": loss_wm.item()}
