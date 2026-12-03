"""测 Volto+ 水印经过真实编解码后的检出率。

干净音频和受保护音频走同一套编解码，用干净音频的 99 分位做阈值，
报受保护音频的检出率。

用法：
    python -m improvement.codec_detection \
        --data-dir ~/data/volto/VoxCeleb1 \
        --protected-dir ~/data/volto/VoxCeleb1_volto_plus \
        --n 200 \
        --conds none aac:64 aac:128 opus:32 opus:64 mp3:128 chain:aac:64,8k,aac:64
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np

from improvement.codec_roundtrip import apply_condition, snr_db

from volto.protect.watermark_td import class_trigger_pattern, trigger_position
from volto.scripts.compression_wm_detect import (
    read_wav, score_at, utt_path,
)

SR = 16000
TRIGGER_SECONDS = 0.1
N_SPEAKERS = 50
TRIG_LEN = int(TRIGGER_SECONDS * SR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="~/data/volto/VoxCeleb1")
    ap.add_argument("--protected-dir", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--conds", nargs="+",
                    default=["none", "aac:64", "aac:96", "aac:128",
                             "opus:24", "opus:32", "opus:64", "mp3:128",
                             "chain:aac:64,8k,aac:64"])
    ap.add_argument("--far-quantile", type=float, default=0.99)
    ap.add_argument("--out", default="results/codec_detection.json")
    args = ap.parse_args()

    root = Path(args.data_dir)
    prot = Path(args.protected_dir)
    splits = json.loads((root / "splits.json").read_text(encoding="utf-8"))
    spk2idx = {s: i for i, s in enumerate(sorted(splits["train_speakers"]))}
    utts = [u for u in splits[args.split] if (prot / "audio" / u).exists()]
    random.Random(args.seed).shuffle(utts)
    utts = utts[: args.n]
    print(f"[detect] n={len(utts)} protected={prot.name}")

    out = {"n": len(utts), "protected_dir": prot.name,
           "far_quantile": args.far_quantile, "conds": {}}

    for cond in args.conds:
        h0, h1, snrs = [], [], []
        for u in utts:
            spk = u.split("/")[0]
            if spk not in spk2idx:
                continue
            i = spk2idx[spk]
            clean = read_wav(utt_path(root, u))
            protw = read_wav(utt_path(prot, u))
            m = min(len(clean), len(protw))
            clean, protw = clean[:m], protw[:m]
            pos = trigger_position(m, i, N_SPEAKERS, TRIG_LEN)
            pat = class_trigger_pattern(i, TRIG_LEN)
            c = apply_condition(clean, cond)
            p = apply_condition(protw, cond)
            h0.append(score_at(c, pos, pat))
            h1.append(score_at(p, pos, pat))
            snrs.append(snr_db(clean, p))
        if not h0:
            continue
        thr = float(np.quantile(h0, args.far_quantile))
        far = float(np.mean(np.array(h0) > thr))
        det = float(np.mean(np.array(h1) > thr))
        rec = {"cond": cond, "n": len(h0), "threshold": thr, "far": far,
               "detect_rate": det, "h0_mean": float(np.mean(h0)),
               "h1_mean": float(np.mean(h1)),
               "snr_mean_db": float(np.mean(snrs))}
        out["conds"][cond] = rec
        print(f"[detect] {cond:24s} thr={thr:+.4f} H0={rec['h0_mean']:+.4f} "
              f"H1={rec['h1_mean']:+.4f} FAR={far*100:.1f}% "
              f"detect={det*100:.1f}% snr={rec['snr_mean_db']:.2f}dB")

    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[done] -> {outp}")


if __name__ == "__main__":
    main()
