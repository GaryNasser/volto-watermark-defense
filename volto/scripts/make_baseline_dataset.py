"""生成基线方法的受攻击数据集：SN（availability attack）与 CUDA（卷积式）。

两种基线都需要"逐类"的扰动，因此先在辅助模型上把每类的扰动学出来，
再施加到该类的所有训练语音上。

用法：
    python -m volto.scripts.make_baseline_dataset --method sn \
        --surrogate-ckpt ~/data/volto/runs/lstm_sv_clean/best.pt \
        --out-dir ~/data/volto/VoxCeleb1_sn --split train
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from ..baselines.noise_baselines import (apply_cuda, apply_sn,
                                         learn_cuda_filters, learn_error_max_noise)
from ..baselines.unlearnable import (learn_emn_noise, learn_rue_noise,
                                     learn_tue_noise, learn_wavefuzz_noise)
from ..data.manifest import SpeakerManifest
from ..metrics.quality import pesq_score, snr_db
from ..protect.surrogate import SurrogateSpeakerModel, load_cmvn_from_feat_dir


def read_wav(path):
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    return wav


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="sn",
                    choices=["sn", "cuda", "emn", "rue", "tue", "wavefuzz"])
    ap.add_argument("--data-dir", default="~/data/volto/VoxCeleb1")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--surrogate-ckpt", default="~/data/volto/runs/lstm_sv_clean/best.pt")
    ap.add_argument("--cmvn-feat-dir", default="~/data/volto/features/VoxCeleb1_clean",
                    help="辅助模型训练用的特征库（取 CMVN 统计量）")
    ap.add_argument("--split", default="train")
    ap.add_argument("--per-class", type=int, default=8)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--noise-seconds", type=float, default=0.5)
    ap.add_argument("--taps", type=int, default=51)
    ap.add_argument("--cuda-objective", default="min", choices=["min", "max"],
                    help="CUDA 的优化目标：min=原始论文（误差最小化），max=误差最大化")
    ap.add_argument("--quality", type=int, default=1, help="是否统计 PESQ/SNR")
    ap.add_argument("--quality-limit", type=int, default=0,
                    help="只对前 N 条统计 PESQ/SNR（0 = 全部；PESQ 很贵，"
                         "全量实验默认抽样 300 条）")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = SpeakerManifest(Path(args.data_dir).expanduser())
    sur = SurrogateSpeakerModel(Path(args.surrogate_ckpt).expanduser(), device,
                                cmvn=load_cmvn_from_feat_dir(args.cmvn_feat_dir))
    spk2id = sur.ckpt.get("spk2id", manifest.speaker2id)

    ids = manifest.utts(args.split)
    if args.limit:
        ids = ids[: args.limit]

    # 1) 每类采样若干条（用于学习扰动）
    by_spk = {}
    for u in ids:
        spk = manifest.by_id[u]["speaker"]
        by_spk.setdefault(spk, []).append(u)
    crop = int(3.0 * 16000)
    wavs_by_class = {}
    for spk, uids in by_spk.items():
        if spk not in spk2id:
            continue
        rows = []
        for u in uids[: args.per_class]:
            w = read_wav(manifest.audio_path(u))
            if len(w) < crop:
                w = np.pad(w, (0, crop - len(w)))
            rows.append(w[:crop])
        if rows:
            wavs_by_class[spk2id[spk]] = torch.from_numpy(np.stack(rows))
    print(f"参与学习扰动的类别数：{len(wavs_by_class)}")

    # 2) 学扰动
    t0 = time.time()
    length = int(args.noise_seconds * 16000)
    if args.method == "sn":
        artifacts = learn_error_max_noise(sur, wavs_by_class,
                                          length_samples=length,
                                          steps=args.steps, device=device)
    elif args.method == "cuda":
        artifacts = learn_cuda_filters(sur, wavs_by_class, taps=args.taps,
                                       steps=args.steps, device=device,
                                       objective=args.cuda_objective)
    elif args.method == "emn":
        artifacts = learn_emn_noise(sur, wavs_by_class, length_samples=length,
                                    steps=args.steps, device=device)
    elif args.method == "rue":
        artifacts = learn_rue_noise(sur, wavs_by_class, length_samples=length,
                                    steps=args.steps, device=device)
    elif args.method == "tue":
        artifacts = learn_tue_noise(sur, wavs_by_class, length_samples=length,
                                    steps=args.steps, device=device)
    else:  # wavefuzz
        artifacts = learn_wavefuzz_noise(sur, wavs_by_class, length_samples=length,
                                         steps=args.steps, device=device)
    learn_s = time.time() - t0
    print(f"扰动学习用时 {learn_s:.1f}s")

    # 3) 施加到所有语音
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    t_apply = time.time()
    rows_out, quality = [], []
    for k, u in enumerate(ids):
        row = manifest.by_id[u]
        spk = row["speaker"]
        wav = read_wav(manifest.audio_path(u))
        if spk in spk2id and spk2id[spk] in artifacts:
            art = artifacts[spk2id[spk]]
            if args.method == "cuda":
                out = apply_cuda(wav, art)
            else:
                out = apply_sn(wav, art, position="start")
        else:
            out = wav
        dest = out_dir / "audio" / spk / Path(row["audio"]).name
        dest.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(dest), np.clip(out, -1.0, 1.0), 16000, subtype="PCM_16")
        rec = {"utt_id": u, "speaker": spk,
               "audio": str(dest.relative_to(out_dir)).replace("\\", "/"),
               "text": row.get("text", ""), "split": row.get("split", "")}
        if args.quality and (args.quality_limit == 0 or k < args.quality_limit):
            n = min(len(wav), len(out))
            rec["pesq_vs_orig"] = pesq_score(wav[:n], out[:n])
            rec["snr_vs_orig"] = snr_db(wav[:n], out[:n])
        rows_out.append(rec)
        if (k + 1) % 500 == 0:
            print(f"  已处理 {k + 1}/{len(ids)}", flush=True)
    t_apply = time.time() - t_apply

    # 生成耗时（论文 Table IV 的口径：**只算施加扰动的时间**，不含上面的
    # 离线学习——论文原文："we only consider the time spent on the actual
    # generation process, excluding any pre-training or offline preparation.
    # ... For methods like CUDA and SN ... generation time refers to the time
    # taken to apply the predefined perturbations."）
    timing = {
        "method": args.method,
        "n": len(ids),
        "learn_s": learn_s,
        "apply_s": t_apply,
        "generation_s": t_apply,
        "per_example_s": t_apply / max(len(ids), 1),
        "learn_per_example_s": learn_s / max(len(ids), 1),
        "per_example_wall_s": (learn_s + t_apply) / max(len(ids), 1),
    }
    (out_dir / "timing.json").write_text(
        json.dumps(timing, ensure_ascii=False, indent=2), encoding="utf-8")

    with (out_dir / "manifest.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows_out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    # 质量统计（与 ProtectPipeline 的 quality.jsonl 同格式，便于统一汇总）
    with (out_dir / "quality.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows_out:
            fh.write(json.dumps({"utt_id": r["utt_id"], "speaker": r["speaker"],
                                 "method": args.method,
                                 "pesq_vs_orig": r.get("pesq_vs_orig"),
                                 "snr_vs_orig": r.get("snr_vs_orig")},
                                ensure_ascii=False) + "\n")
    src_splits = manifest.dir / "splits.json"
    if src_splits.exists():
        (out_dir / "splits.json").write_text(src_splits.read_text(encoding="utf-8"),
                                              encoding="utf-8")
    print(f"[done] {len(rows_out)} 条 -> {out_dir}")


if __name__ == "__main__":
    main()
