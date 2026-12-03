"""预计算 Table III「完整两阶段流水线」口径（B'）需要的 Stage-1 结果。

verify_watermark.py 的 B' 口径要对待查询音频现算 Stage-1（ACO 搜索很贵，
一条 10~30 s）。这里把用到的 utterance 提前算好并落盘到缓存目录，
verify_watermark.py 的 Stage1Cache 会直接命中缓存。

选取规则与 verify_watermark.py **完全一致**（缓存键依赖这套规则）：
  * 测试集里每个说话人取前 n_query 条；
  * 说话人 si 的冒充者是 speakers[(si+1) % n] 与 speakers[(si+2) % n]，
    各取前 n_query 条；
  * 缓存文件名 `<speaker>__<stem>.wav`。

用法：
    python -m volto.scripts.precompute_stage1_cache \
        --data-dir ~/data/volto/VoxCeleb1 \
        --cmvn-feat-dir ~/data/volto/features/VoxCeleb1_clean \
        --surrogate-ckpt ~/data/volto/runs/lstm_sv_clean_closed/best.pt \
        --out-dir ~/data/volto/cache/stage1_test
"""

import argparse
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
    ap.add_argument("--cmvn-feat-dir", default="~/data/volto/features/VoxCeleb1_clean")
    ap.add_argument("--surrogate-ckpt", default="~/data/volto/runs/lstm_sv_clean_closed/best.pt")
    ap.add_argument("--out-dir", default="~/data/volto/cache/stage1_test")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n-query", type=int, default=10,
                    help="每个冒充者取几条（与 verify_watermark 的 --n-query 一致）")
    ap.add_argument("--n-impostor", type=int, default=2,
                    help="每个说话人取几个冒充者（与 verify_watermark 的 --n-impostor 一致）")
    ap.add_argument("--max-per-speaker", type=int, default=0,
                    help=">0 时每个冒充者说话人只用前这么多条（控成本；"
                         "verify_watermark 侧用 --pipeline-n-query 对齐）")
    ap.add_argument("--limit", type=int, default=0, help="最多处理多少条（调试用）")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "auto"
                                     and torch.cuda.is_available()) else args.device)
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = SpeakerManifest(Path(args.data_dir).expanduser())
    cfg = load_config()

    by_spk = {}
    for u in manifest.utts(args.split):
        by_spk.setdefault(manifest.by_id[u]["speaker"], []).append(u)
    speakers = sorted(by_spk)

    # —— 与 verify_watermark.py 同样的冒充者选取 ——
    nq = args.n_query
    if args.max_per_speaker > 0:
        nq = min(nq, args.max_per_speaker)
    need = []          # [(speaker, utt_id)]
    seen = set()
    for si, spk in enumerate(speakers):
        if len(by_spk[spk]) < 2:
            continue
        for k in range(1, args.n_impostor + 1):
            other = speakers[(si + k) % len(speakers)]
            for u in by_spk[other][:nq]:
                if u not in seen:
                    seen.add(u)
                    need.append((other, u))
    print(f"需要 Stage-1 的 utterance：{len(need)} 条（{args.split} split）", flush=True)

    cmvn = load_cmvn_from_feat_dir(args.cmvn_feat_dir)
    surrogate = SurrogateSpeakerModel(Path(args.surrogate_ckpt).expanduser(),
                                      device, cmvn=cmvn)
    protector = Stage1Protector(surrogate, cfg.protect, device, seed=0,
                                log=lambda *a: None)

    todo = [(s, u) for s, u in need
            if not (out_dir / (f"{s}__{Path(manifest.by_id[u]['audio']).stem}.wav")).exists()]
    print(f"待计算 {len(todo)} 条（缓存已存在 {len(need) - len(todo)} 条）", flush=True)
    if args.limit:
        todo = todo[: args.limit]

    t0 = time.time()
    for i, (spk, u) in enumerate(todo):
        meta = manifest.by_id[u]
        wav, sr = sf.read(str(manifest.audio_path(u)), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        x = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32)).to(device)
        ts = time.time()
        with torch.no_grad():
            out = protector.protect(x)
        y = out.audio.detach().cpu().numpy()
        p = out_dir / (f"{spk}__{Path(meta['audio']).stem}.wav")
        sf.write(str(p), np.clip(y, -1, 1), 16000, subtype="PCM_16")
        dt = time.time() - ts
        el = time.time() - t0
        print(f"[{i + 1}/{len(todo)}] {p.name}  {dt:.1f}s  "
              f"已用 {el / 60:.1f} min  预计剩余 {(el / (i + 1)) * (len(todo) - i - 1) / 60:.1f} min",
              flush=True)
    print("STAGE1_CACHE_DONE", flush=True)


if __name__ == "__main__":
    main()
