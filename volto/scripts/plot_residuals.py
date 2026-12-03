"""对照论文 Fig. 5 / Fig. 6：波形残差与谱带宽残差的对比图。

Fig. 5：每个方法一格，画 clean 波形、修改后波形，以及残差 |modified - clean|。
        论文的结论：SN / EMN / RUE / TUE 的残差几乎被压平（波形结构被抹掉），
        CUDA 的扰动局部但时间上不均匀，而 Volto+ / Volto 保留了原波形的时间结构、
        残差幅度又小。

Fig. 6：|modified - clean| 的**谱**残差（频谱带宽对比）。
        论文的结论：SN 等基线在 1500~2500 Hz 附近有明显的额外噪声成分，
        Volto+ / Volto 的谱带宽更平滑、残差更低。

用法：
    python -m volto.scripts.plot_residuals \
        --data-dir ~/data/volto/VoxCeleb1 \
        --datasets VoxCeleb1_stage1 VoxCeleb1_volto_plus VoxCeleb1_volto_star \
                    VoxCeleb1_sn VoxCeleb1_cuda \
        --out-prefix results/fig
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
import torchaudio

from ..data.manifest import SpeakerManifest

LABEL = {
    "VoxCeleb1_stage1": "Volto (Stage-1)",
    "VoxCeleb1_volto_plus": "Volto+",
    "VoxCeleb1_volto_star": "Volto*",
    "VoxCeleb1_sn": "SN",
    "VoxCeleb1_cuda": "CUDA",
    "VoxCeleb1_clean": "Clean",
}


def read(path):
    w, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if w.ndim > 1:
        w = w.mean(axis=1)
    return w


def spectral_residual(a, b, n_fft=512, hop=160):
    """|spec(b) - spec(a)| 的平均幅度（沿时间），返回 (freqs, mag)。"""
    def spec(x):
        t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).unsqueeze(0)
        return torch.stft(t, n_fft=n_fft, hop_length=hop, win_length=400,
                          window=torch.hann_window(400), center=True,
                          return_complex=True).abs()
    sa, sb = spec(a), spec(b)
    n = min(sa.shape[-1], sb.shape[-1])
    d = (sb[..., :n] - sa[..., :n]).mean(dim=-1).numpy()[0]
    freqs = np.linspace(0, 8000, d.shape[0])
    return freqs, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="~/data/volto/VoxCeleb1")
    ap.add_argument("--datasets", nargs="+",
                    default=["VoxCeleb1_stage1", "VoxCeleb1_volto_plus",
                             "VoxCeleb1_volto_star", "VoxCeleb1_sn", "VoxCeleb1_cuda"])
    ap.add_argument("--root", default="~/data/volto")
    ap.add_argument("--utt-id", default=None, help="不指定就取第一条")
    ap.add_argument("--out-prefix", default="results/fig")
    args = ap.parse_args()

    root = Path(args.root).expanduser()
    manifest = SpeakerManifest(Path(args.data_dir).expanduser())
    ids = manifest.utts("train")
    uid = args.utt_id or ids[0]
    row = manifest.by_id[uid]
    clean = read(manifest.audio_path(uid))
    t = np.arange(len(clean)) / 16000.0
    print(f"样例 {uid}（{row['speaker']}），时长 {len(clean) / 16000:.1f}s")

    avail = []
    for d in args.datasets:
        p = root / d / "audio" / row["speaker"] / Path(row["audio"]).name
        if p.exists():
            avail.append((d, p))
        else:
            print(f"  跳过 {d}（没有 {p}）")
    if not avail:
        return

    # ---------- Fig. 5：波形 + 残差 ----------
    n = len(avail)
    fig, axes = plt.subplots(3, n, figsize=(4.2 * n, 7.2), squeeze=False)
    for j, (name, p) in enumerate(avail):
        mod = read(p)
        L = min(len(clean), len(mod))
        res = np.abs(mod[:L] - clean[:L])
        axes[0][j].plot(t[:L], clean[:L], lw=0.4, color="#1f77b4")
        axes[0][j].set_title(f"{LABEL.get(name, name)}\nclean waveform")
        axes[1][j].plot(t[:L], mod[:L], lw=0.4, color="#d62728")
        axes[1][j].set_title("modified waveform")
        axes[2][j].plot(t[:L], res, lw=0.4, color="#2ca02c")
        axes[2][j].set_title(f"|modified - clean|   (RMS {np.sqrt((res ** 2).mean()):.4f})")
        for r in range(3):
            axes[r][j].set_xlim(0, t[min(L, len(t)) - 1])
            axes[r][j].set_xlabel("time (s)")
    axes[0][0].set_ylabel("amplitude")
    fig.suptitle("Fig. 5 (comparison): waveform and residual |modified - clean|")
    fig.tight_layout()
    out5 = Path(args.out_prefix + "5_residual_waveform.png")
    out5.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out5, dpi=130)
    print(f"[done] -> {out5}")

    # ---------- Fig. 6：谱残差 ----------
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 3.6), squeeze=False)
    for j, (name, p) in enumerate(avail):
        mod = read(p)
        L = min(len(clean), len(mod))
        f, d = spectral_residual(clean[:L], mod[:L])
        axes[0][j].plot(f, d, lw=0.8, color="#d62728")
        axes[0][j].set_title(LABEL.get(name, name))
        axes[0][j].set_xlabel("frequency (Hz)")
        axes[0][j].set_ylim(bottom=0)
    axes[0][0].set_ylabel("|spectral| residual")
    fig.suptitle("Fig. 6 (comparison): spectral bandwidth residual |modified - clean|")
    fig.tight_layout()
    out6 = Path(args.out_prefix + "6_spectral_residual.png")
    fig.savefig(out6, dpi=130)
    print(f"[done] -> {out6}")


if __name__ == "__main__":
    main()
