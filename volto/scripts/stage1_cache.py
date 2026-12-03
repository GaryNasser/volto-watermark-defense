"""并行计算 Stage-1 结果并写入缓存目录。

Stage-1 的 ACO 搜索是整条流水线里最贵的一步（每条语音若干次辅助模型前向）。
这个脚本只做"算 Stage-1、存缓存"，把数据切成若干分片后可以多进程并行：

    for i in 0 1 2 3; do
      python -m volto.scripts.stage1_cache --shard $i --num-shards 4 &
    done; wait

缓存格式：<cache>/<speaker>/<utt_stem>.wav（16 kHz PCM_16），
与 ProtectPipeline 的 --stage1-cache 目录格式一致，所以后续
Stage-1 / Volto+ / Volto* 三种方法可以直接复用，不必重算 ACO。
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from ..config import load_config
from ..data.manifest import SpeakerManifest
from ..protect.stage1 import Stage1Protector
from ..protect.surrogate import SurrogateSpeakerModel, load_cmvn_from_feat_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="~/data/volto/VoxCeleb1")
    ap.add_argument("--cache-dir", required=True, help="Stage-1 缓存目录")
    ap.add_argument("--surrogate-ckpt", default="~/data/volto/runs/lstm_sv_clean_closed/best.pt")
    ap.add_argument("--cmvn-feat-dir", default="~/data/volto/features/VoxCeleb1_clean")
    ap.add_argument("--config", default=None, help="自定义 YAML 配置")
    ap.add_argument("--split", default="train")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_config(args.config)
    manifest = SpeakerManifest(Path(args.data_dir).expanduser())
    sur = SurrogateSpeakerModel(Path(args.surrogate_ckpt).expanduser(), device,
                                 cmvn=load_cmvn_from_feat_dir(args.cmvn_feat_dir))
    cache = Path(args.cache_dir).expanduser()
    cache.mkdir(parents=True, exist_ok=True)

    ids = manifest.utts(args.split)
    if args.limit:
        ids = ids[: args.limit]
    ids = ids[args.shard::args.num_shards]

    log_path = cache / f"stage1_log_shard{args.shard}.jsonl"
    t0 = time.time()
    done = 0
    failed = 0
    for k, uid in enumerate(ids):
        row = manifest.by_id[uid]
        dest = cache / row["speaker"] / (Path(row["audio"]).stem + ".wav")
        if dest.exists():
            done += 1
            continue
        wav, sr = sf.read(str(manifest.audio_path(uid)), dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        assert sr == 16000, f"{uid} 采样率 {sr}"
        x = torch.from_numpy(np.asarray(wav, dtype=np.float32)).to(device)
        # WSL2 + 笔记本 GPU 上多进程共用一块卡时，驱动偶尔会抛
        # "CUDA error: unknown error"（进程级故障，重试即可恢复）。
        # 这里对单条样本重试若干次；仍失败就跳过这条（外层的分片重跑会补上）。
        out = None
        for attempt in range(3):
            try:
                p1 = Stage1Protector(sur, cfg.protect, device,
                                     seed=args.seed + k, log=lambda *a, **kw: None)
                out = p1.protect(x)
                break
            except Exception as e:  # noqa: BLE001
                print(f"[shard {args.shard}] {uid} 第 {attempt + 1} 次失败：{e}",
                      flush=True)
                time.sleep(2.0)
        if out is None:
            failed += 1
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(dest), np.clip(out.audio.detach().cpu().numpy(), -1, 1), 16000,
                 subtype="PCM_16")
        rec = {"utt_id": uid, "speaker": row["speaker"], "t_star": out.threshold,
               "long_sim": out.long_sim, "aco_sim": out.aco_sim, "aco_pesq": out.aco_pesq,
               "pesq": out.pesq, "snr": out.snr, "found": out.found,
               "fallback": out.fallback, "n_aco_bins": len(out.aco_bins),
               "elapsed": time.time() - t0}
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        done += 1
        if (k + 1) % 20 == 0:
            el = time.time() - t0
            print(f"[shard {args.shard}] {k + 1}/{len(ids)} "
                  f"{el / max(k + 1, 1):.2f}s/样本", flush=True)
    print(f"[shard {args.shard}] 完成 {done}/{len(ids)}，失败 {failed}，"
          f"用时 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
