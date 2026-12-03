"""对已有数据集施加「压缩/量化/降采样」，生成新的训练集（论文 Table VII）。

论文 Table VII：把受保护数据（以及干净数据）先过一遍常见的音频处理
（下采样 / MP3 / 量化），再拿去训练模型，考察保护效果是否被这些处理破坏。

本脚本只做「数据变换」，训练/评测由 run_compression_ablation.py 负责。

用法：
    python -m volto.scripts.make_compressed_dataset \
        --src-dir ~/data/volto/VoxCeleb1_volto_plus \
        --out-dir ~/data/volto/VoxCeleb1_volto_plus_mp3_128 \
        --mode mp3 --value 128
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def read_wav(path):
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    return wav


def downsample(x, sr_in, sr_out):
    """降采样到 sr_out 再重采样回 sr_in（模型输入固定 16 kHz）。"""
    if sr_out >= sr_in:
        return x
    g = np.gcd(int(sr_in), int(sr_out))
    y = resample_poly(x, int(sr_out) // g, int(sr_in) // g)
    y = resample_poly(y, int(sr_in) // g, int(sr_out) // g)
    if len(y) < len(x):
        y = np.pad(y, (0, len(x) - len(y)))
    return y[: len(x)].astype(np.float32)


def quantize(x, bits):
    """均匀量化到 bits 位（对称）。"""
    levels = 2 ** (bits - 1) - 1
    q = np.round(np.clip(x, -1.0, 1.0) * levels) / levels
    return q.astype(np.float32)


def mp3_roundtrip(x, sr, bitrate_kbps=128):
    """MP3 编解码往返。

    优先用 ffmpeg 指定码率（64/128/192 kbps 才可区分）；没有 ffmpeg 时退回
    libsndfile（它不暴露码率参数，三种码率会变成同一个实际码率，登记为 ）。
    """
    import shutil
    import subprocess

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "t.mp3"
        wavp = Path(td) / "t.wav"
        if shutil.which("ffmpeg"):
            sf.write(str(wavp), np.clip(x, -1.0, 1.0), sr, subtype="PCM_16")
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", str(wavp),
                 "-codec:a", "libmp3lame", "-b:a", f"{int(bitrate_kbps)}k",
                 str(p)],
                check=True,
            )
        elif shutil.which("lame"):
            sf.write(str(wavp), np.clip(x, -1.0, 1.0), sr, subtype="PCM_16")
            subprocess.run(
                ["lame", "--quiet", "-b", str(int(bitrate_kbps)), str(wavp), str(p)],
                check=True,
            )
        else:
            sf.write(str(p), np.clip(x, -1.0, 1.0), sr, format="MP3")
        y, sr2 = sf.read(str(p), dtype="float32", always_2d=False)
        if y.ndim > 1:
            y = y.mean(axis=1)
        if len(y) < len(x):
            y = np.pad(y, (0, len(x) - len(y)))
        return y[: len(x)].astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--mode", required=True,
                    choices=["downsample", "mp3", "quantize", "none"])
    ap.add_argument("--value", type=float, default=0,
                    help="downsample: 目标采样率(Hz)；mp3: 码率(kbps)；quantize: 位数")
    ap.add_argument("--split", default="train")
    args = ap.parse_args()

    src = Path(args.src_dir).expanduser()
    out = Path(args.out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(l) for l in
            (src / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.split != "all":
        # 优先按 splits.json 选（闭集切分：train 4000 / test 982）。
        # manifest 自带的 "split" 字段是上游 HF 数据集的原始划分
        # （train 12000 / validation 2609），与本项目的闭集切分不是一回事——
        # 按它筛会把 test 筛成 0 行、把 train 筛成 12000 行。
        sp = src / "splits.json"
        split_ids = None
        if sp.exists():
            try:
                obj = json.loads(sp.read_text(encoding="utf-8"))
                if isinstance(obj.get(args.split), list):
                    split_ids = set(obj[args.split])
            except Exception:
                split_ids = None
        if split_ids is not None:
            rows = [r for r in rows if r["utt_id"] in split_ids]
        else:
            rows = [r for r in rows if r.get("split", args.split) == args.split]
    print(f"[compress] {src.name} -> {out.name}  mode={args.mode} value={args.value} "
          f"n={len(rows)}")

    for r in rows:
        parts = Path(r["audio"]).parts
        rel = "/".join(parts[-3:]) if len(parts) >= 3 and parts[-3] == "audio" \
            else "/".join(parts[-2:])
        src_wav = src.joinpath(*rel.split("/"))
        x = read_wav(src_wav)
        if args.mode == "downsample":
            y = downsample(x, 16000, int(args.value))
        elif args.mode == "mp3":
            y = mp3_roundtrip(x, 16000, int(args.value))
        elif args.mode == "quantize":
            y = quantize(x, int(args.value))
        else:
            y = x
        dest = out / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(dest), np.clip(y, -1.0, 1.0), 16000, subtype="PCM_16")

    with (out / "manifest.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    sp = src / "splits.json"
    if sp.exists():
        shutil.copy2(sp, out / "splits.json")
    print(f"[done] -> {out}")


if __name__ == "__main__":
    main()
