"""预计算 Fbank 特征库（训练前必跑）。

用法：
    python -m volto.scripts.precompute --data-dir ~/data/volto/VoxCeleb1 \
        --feat-dir ~/data/volto/features/VoxCeleb1_clean
"""

import argparse
from pathlib import Path

from ..data.feats import FeatureStore
from ..data.manifest import SpeakerManifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="~/data/volto/VoxCeleb1")
    ap.add_argument("--feat-dir", default="~/data/volto/features/VoxCeleb1_clean")
    ap.add_argument("--splits-name", default="splits.json")
    args = ap.parse_args()

    data_dir = Path(args.data_dir).expanduser()
    feat_dir = Path(args.feat_dir).expanduser()
    manifest = SpeakerManifest(data_dir, splits_name=args.splits_name)
    ids = [r["utt_id"] for r in manifest.rows]
    paths = [manifest.audio_path(u) for u in ids]
    missing = [u for u, p in zip(ids, paths) if not p.exists()]
    if missing:
        print(f"缺少 {len(missing)} 个音频，例如 {missing[:3]}")
        bad = set(missing)
        ids = [u for u in ids if u not in bad]
        paths = [manifest.audio_path(u) for u in ids]
    if not ids:
        raise SystemExit(f"{data_dir} 下找不到任何音频，检查 manifest 的 audio 字段")

    store = FeatureStore(feat_dir)
    if len(store) != len(ids):
        print(f"重建特征库（已有 {len(store)}，需要 {len(ids)}）")
        store.build(ids, paths)
    else:
        print(f"特征库已完整：{len(store)} 条")

    train_ids = [u for u in manifest.utts("train") if u in store]
    store.compute_cmvn(train_ids)
    print(f"[done] {feat_dir}")


if __name__ == "__main__":
    main()
