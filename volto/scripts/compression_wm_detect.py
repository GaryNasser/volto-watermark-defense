"""Table VII 的第二种近似：水印经过压缩 / 降采样 / 量化后还能不能被**检出**。

与 `run_compression_ablation.py`（压缩后重训、看保护是否还在）不同，这里直接
检验水印信号本身：

  * Volto+ 的水印是**已知的、说话人专属的**高斯图案（`class_trigger_pattern`），
    叠加在由 `trigger_position` 决定的固定位置上。检测器知道图案与位置、
    不知道幅度，因此可以用**匹配滤波**（归一化互相关）做检出：
        rho = <y_seg, p> / (||y_seg|| * ||p||)
    其中 y_seg 是待检音频在触发位置的 0.1 s 片段。
  * H0（无水印）的统计量用**同一条干净音频**在同一位置算；阈值取 H0 的 99 分位，
    于是「误检率 = 1%」由构造保证，报告的是**检出率**（H1 超过阈值的比例）。
  * 对每种压缩条件，H0 与 H1 都用同一种压缩处理，避免压缩本身改变统计量分布。

限制：
  * 只适用于 Volto+（时域固定图案）。Volto* 的水印由 U-Net 生成、没有解析图案，
    检测器是判别器 D（见 `check_watermark_recovery.py`），本脚本不覆盖。
  * 这是「水印可检出性」，不是论文 Table VII 的「压缩后模型性能」；两者互补。

用法：
    python -m volto.scripts.compression_wm_detect \
        --protected-dir ~/data/volto/VoxCeleb1_volto_plus --n 1000
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import soundfile as sf

from ..protect.watermark_td import class_trigger_pattern, trigger_position
from .make_compressed_dataset import downsample, mp3_roundtrip, quantize, read_wav

SR = 16000
TRIGGER_SECONDS = 0.1
N_SPEAKERS = 50


def apply_cond(x, mode, value):
    if mode == "downsample":
        return downsample(x, SR, int(value))
    if mode == "mp3":
        return mp3_roundtrip(x, SR, int(value))
    if mode == "quantize":
        return quantize(x, int(value))
    return x


def score_at(x, pos, pat):
    """触发位置上的归一化互相关。"""
    seg = x[pos: pos + len(pat)]
    if len(seg) < len(pat):
        seg = np.pad(seg, (0, len(pat) - len(seg)))
    seg = seg.astype(np.float64)
    s = seg - seg.mean()
    p = pat.astype(np.float64) - pat.mean()
    den = np.linalg.norm(s) * np.linalg.norm(p)
    if den <= 1e-12:
        return 0.0
    return float(np.dot(s, p) / den)


def utt_path(root, utt_id):
    return Path(root) / "audio" / utt_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="~/data/volto/VoxCeleb1")
    ap.add_argument("--protected-dir", default="~/data/volto/VoxCeleb1_volto_plus")
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--conds", nargs="+",
                    default=["none:0", "downsample:8000", "mp3:128", "quantize:8"])
    ap.add_argument("--far-quantile", type=float, default=0.99)
    ap.add_argument("--out", default="results/table7_wm_detect.json")
    args = ap.parse_args()

    root = Path(args.data_dir).expanduser()
    prot = Path(args.protected_dir).expanduser()
    splits = json.loads((root / "splits.json").read_text(encoding="utf-8"))
    spk2idx = {s: i for i, s in enumerate(sorted(splits["train_speakers"]))}
    utts = [u for u in splits[args.split] if (prot / "audio" / u).exists()]
    random.Random(args.seed).shuffle(utts)
    utts = utts[: args.n]
    print(f"[detect] n={len(utts)}  protected={prot.name}")

    trig_len = int(TRIGGER_SECONDS * SR)
    conds = []
    for c in args.conds:
        mode, _, val = c.partition(":")
        conds.append((c, mode, float(val or 0)))

    out = {"n": len(utts), "protected_dir": prot.name,
           "far_quantile": args.far_quantile, "conds": {}}

    for name, mode, value in conds:
        h0, h1 = [], []
        for u in utts:
            spk = u.split("/")[0]
            if spk not in spk2idx:
                continue
            i = spk2idx[spk]
            clean = read_wav(utt_path(root, u))
            protw = read_wav(utt_path(prot, u))
            m = min(len(clean), len(protw))
            clean, protw = clean[:m], protw[:m]
            pos = trigger_position(m, i, N_SPEAKERS, trig_len)
            pat = class_trigger_pattern(i, trig_len)
            h0.append(score_at(apply_cond(clean, mode, value), pos, pat))
            h1.append(score_at(apply_cond(protw, mode, value), pos, pat))
        if not h0:
            continue
        thr = float(np.quantile(h0, args.far_quantile))
        far = float(np.mean(np.array(h0) > thr))
        det = float(np.mean(np.array(h1) > thr))
        rec = {"mode": mode, "value": value, "n": len(h0),
               "threshold": thr, "far": far, "detect_rate": det,
               "h0_mean": float(np.mean(h0)), "h1_mean": float(np.mean(h1)),
               "h0_p99": thr, "h1_p05": float(np.quantile(h1, 0.05))}
        out["conds"][name] = rec
        print(f"[detect] {name:18s} thr={thr:.4f} H0={rec['h0_mean']:+.4f} "
              f"H1={rec['h1_mean']:+.4f} FAR={far*100:.1f}% detect={det*100:.1f}%")

    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[done] -> {outp}")


if __name__ == "__main__":
    main()
