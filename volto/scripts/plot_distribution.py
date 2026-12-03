"""对照论文 Fig. 4：受保护样本与干净样本的 MFCC-PCA 分布对比。

论文原文："To better visualize, we modify 10% of the training data. The results
are shown in Fig. 4, where blue points represent clean examples, and red ones
represent unlearnable examples."

做法：对每个受保护数据集，取训练集的 10%，逐条算 MFCC（均值+方差展开成向量），
与干净版本合在一起做 PCA（2 维），画散点图。

用法：
    python3 -m volto.scripts.plot_distribution \
        --data-dir ~/data/volto/VoxCeleb1 \
        --datasets VoxCeleb1_stage1 VoxCeleb1_volto_plus VoxCeleb1_volto_star \
                    VoxCeleb1_sn VoxCeleb1_cuda \
        --out results/fig4_distribution.png
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
import torchaudio

from ..data.manifest import SpeakerManifest


def mfcc(wav: np.ndarray, sr: int = 16000, n_mfcc: int = 20) -> np.ndarray:
    """返回该 utterance 的 MFCC（按帧取均值，20 维 -> 一条语音一个点）。"""
    t = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32)).unsqueeze(0)
    m = torchaudio.compliance.kaldi.mfcc(t, num_ceps=n_mfcc,
                                          sample_frequency=sr)
    return m.numpy().astype(np.float32).mean(axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="~/data/volto/VoxCeleb1")
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--data-root", default="~/data/volto")
    ap.add_argument("--frac", type=float, default=0.1, help="论文说改 10% 的训练数据")
    ap.add_argument("--n-mfcc", type=int, default=20)
    ap.add_argument("--out", default="results/fig4_distribution.png")
    args = ap.parse_args()

    root = Path(args.data_root).expanduser()
    src = SpeakerManifest(Path(args.data_dir).expanduser())
    train_ids = src.utts("train")
    rng = np.random.RandomState(42)
    # 只取一部分做 PCA（干净 + 各方法用同一批 utterance，保证可比）
    sel = set(rng.permutation(train_ids)[: int(len(train_ids) * args.frac)].tolist())

    def load(manifest, ids):
        rows = []
        for u in ids:
            p = manifest.audio_path(u)
            if not Path(p).exists():
                continue
            wav, sr = sf.read(str(p), dtype="float32", always_2d=False)
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            if sr != 16000:
                t = torch.from_numpy(wav).view(1, -1)
                wav = torchaudio.functional.resample(t, sr, 16000).squeeze(0).numpy()
            rows.append(mfcc(wav, n_mfcc=args.n_mfcc))
        return np.stack(rows, axis=0) if rows else None

    print(f"取 {len(sel)}/{len(train_ids)} 条训练语音做 PCA（论文：10%）")
    clean = load(src, sorted(sel))
    prot = {}
    for name in args.datasets:
        m = SpeakerManifest(root / name)
        x = load(m, sorted(sel))
        prot[name] = x
        print(f"  {name}: {None if x is None else x.shape}")

    n = min(len(clean), min(len(v) for v in prot.values() if v is not None))
    X = np.concatenate([clean[:n]] + [v[:n] for v in prot.values()], axis=0)
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-9
    X = (X - mu) / sd
    # PCA（不用 sklearn 的随机化 SVD，保证结果稳定）
    U, S, Vt = np.linalg.svd(X - X.mean(axis=0), full_matrices=False)
    Y = (X - X.mean(axis=0)) @ Vt[:2].T

    fig, axes = plt.subplots(1, len(prot), figsize=(4 * len(prot), 4))
    if len(prot) == 1:
        axes = [axes]
    for ax, (name, _) in zip(axes, prot.items()):
        ax.scatter(Y[:n, 0], Y[:n, 1], s=14, alpha=0.6, label="clean", c="#1f77b4")
        off = n
        ax.scatter(Y[off:off + n, 0], Y[off:off + n, 1], s=14, alpha=0.6,
                   label="unlearnable", c="#d62728")
        ax.set_title(name.replace("VoxCeleb1_", ""))
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.legend(loc="best", fontsize=8)
        off += n
    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    print(f"[done] -> {out}")

    # 定量版 Fig. 4 的结论：受保护样本与干净样本的位移（相对于干净数据自身的离散度）
    cz = (clean[:n] - clean[:n].mean(axis=0)) / (clean[:n].std(axis=0) + 1e-9)
    spread = float(np.linalg.norm(cz, axis=1).mean())
    print("\n| 方法 | 平均位移（干净样本离散度的倍数） |")
    print("|---|---|")
    stats = {}
    for name, v in prot.items():
        v = v[:n]
        d = v - clean[:n]
        disp = float(np.linalg.norm(d, axis=1).mean())
        stats[name] = disp / max(spread, 1e-9)
        print(f"| {name.replace('VoxCeleb1_', '')} | {stats[name]:.3f} |")


if __name__ == "__main__":
    main()
