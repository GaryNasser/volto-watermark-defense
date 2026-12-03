"""论文 Table V：用 WV-MOS / UTMOS 预测受保护音频的感知 MOS。

论文 Table V 用两个预测器：
  * WV-MOS  [74] Andreev et al., HiFi++ (Interspeech'23)
      https://github.com/AndreevP/wvmos
  * UT-MOS  [75] Saeki et al., UTMOS22 (Interspeech'22)
      通过 speechmos / torch.hub 的 `utmos22_strong` 权重

本脚本对某个数据集（manifest + audio）的 train split 逐条打分，输出
{"model": ..., "n": ..., "mean": ..., "std": ..., "min": ..., "max": ...}。

用法：
    python -m volto.scripts.eval_mos --data-dir ~/data/volto/VoxCeleb1 \
        --model utmos --out results/full/mos_vox_clean.json --limit 500
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch


def read_wav(path):
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        import librosa
        wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
    return np.ascontiguousarray(wav, dtype=np.float32)


def load_rows(data_dir: Path, split: str):
    rows = [json.loads(l) for l in
            (data_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()]
    sp = data_dir / "splits.json"
    if sp.exists():
        ids = set(json.loads(sp.read_text(encoding="utf-8")).get(split, []))
        rows = [r for r in rows if r["utt_id"] in ids]
    else:
        rows = [r for r in rows if r.get("split", split) == split]
    return rows


def audio_path(data_dir: Path, row):
    parts = Path(row["audio"]).parts
    if len(parts) >= 3 and parts[-3] == "audio":
        return data_dir.joinpath(*parts[-3:])
    return data_dir.joinpath(*parts[-2:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="utmos", choices=["utmos", "wvmos"])
    ap.add_argument("--split", default="train")
    ap.add_argument("--limit", type=int, default=0,
                    help="最多评多少条（0 = 全部；Table V 建议 500 条抽样）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--wvmos-repo", default="/root/wvmos",
                    help="AndreevP/wvmos 的本地 clone 路径")
    args = ap.parse_args()

    data_dir = Path(args.data_dir).expanduser()
    rows = load_rows(data_dir, args.split)
    if args.limit and len(rows) > args.limit:
        rng = np.random.RandomState(args.seed)
        idx = rng.choice(len(rows), size=args.limit, replace=False)
        rows = [rows[i] for i in sorted(idx)]
    if not rows:
        raise SystemExit(f"{data_dir} 的 {args.split} split 没有数据")
    paths = [audio_path(data_dir, r) for r in rows]
    print(f"[mos] {args.model}  {len(paths)} 条  {data_dir}", flush=True)

    if args.model == "utmos":
        predictor = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong",
                                   trust_repo=True)
        if args.device == "cuda" and torch.cuda.is_available():
            predictor = predictor.cuda()
        scores = []
        for i, p in enumerate(paths):
            wav = torch.from_numpy(read_wav(p)).unsqueeze(0)
            if args.device == "cuda" and torch.cuda.is_available():
                wav = wav.cuda()
            with torch.no_grad():
                s = predictor(wav, 16000)
            scores.append(float(s.reshape(-1)[0]))
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(paths)}", flush=True)
    else:
        # WV-MOS 的 checkpoint 是 Lightning 格式；本机没装 pytorch_lightning 时
        # 用最小 stub 让它能反序列化（只取 state_dict，不构造 Trainer）。
        try:
            import pytorch_lightning  # noqa: F401
        except ImportError:
            import types
            for _n in ("pytorch_lightning", "pytorch_lightning.callbacks",
                       "pytorch_lightning.callbacks.model_checkpoint",
                       "pytorch_lightning.utilities",
                       "pytorch_lightning.utilities.types"):
                sys.modules[_n] = types.ModuleType(_n)

            class _ModelCheckpoint:
                pass

            for _n in ("pytorch_lightning",
                       "pytorch_lightning.callbacks",
                       "pytorch_lightning.callbacks.model_checkpoint"):
                setattr(sys.modules[_n], "ModelCheckpoint", _ModelCheckpoint)
        sys.path.insert(0, args.wvmos_repo)
        from wvmos import get_wvmos
        model = get_wvmos(cuda=(args.device == "cuda" and torch.cuda.is_available()))
        scores = []
        for i, p in enumerate(paths):
            scores.append(float(model.calculate_one(str(p))))
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(paths)}", flush=True)

    arr = np.asarray(scores, dtype=np.float64)
    out = {
        "model": args.model,
        "data_dir": str(data_dir),
        "split": args.split,
        "n": int(len(arr)),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] mean={out['mean']:.4f} std={out['std']:.4f} n={out['n']} -> {outp}")


if __name__ == "__main__":
    main()
