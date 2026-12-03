"""评测某个 checkpoint 的说话人识别性能（EER / ACC）。

用法：
    python -m volto.scripts.eval_speaker --ckpt ~/data/volto/runs/tdnn_clean/best.pt \
        --data-dir ~/data/volto/VoxCeleb1 --feat-dir ~/data/volto/features/VoxCeleb1_clean \
        --out results/tdnn_clean.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..data.feats import FeatureStore
from ..data.manifest import SpeakerManifest
from ..embed import embed_dataset, load_model
from ..eval import evaluate_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", default="~/data/volto/VoxCeleb1")
    ap.add_argument("--feat-dir", default="~/data/volto/features/VoxCeleb1_clean")
    ap.add_argument("--test-data-dir", default=None, help="干净测试集 manifest 目录")
    ap.add_argument("--test-feat-dir", default=None, help="干净测试集特征库")
    ap.add_argument("--cmvn-feat-dir", default=None,
                    help="取 CMVN 统计量的特征库（默认用 --feat-dir，即训练时的归一化）")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--crop-seconds", type=float, default=0.0,
                    help="评测时裁成定长片段（秒）。0 = 用整条音频")
    ap.add_argument("--crop-from-start", type=int, default=0,
                    help="裁剪从波形开头开始（ 变体：训练裁剪固定从 0 开始）")
    ap.add_argument("--embed-batch-size", type=int, default=32,
                    help="embedding 批大小；2D-conv 模型整条评测时用 8 防 OOM")
    args = ap.parse_args()

    data_dir = Path(args.data_dir).expanduser()
    feat_dir = Path(args.feat_dir).expanduser()
    manifest = SpeakerManifest(Path(args.test_data_dir).expanduser() if args.test_data_dir
                               else data_dir)
    store = FeatureStore(Path(args.test_feat_dir).expanduser() if args.test_feat_dir
                         else feat_dir)
    ids = [u for u in manifest.utts(args.split) if u in store]
    model, ckpt = load_model(args.ckpt)
    mean, std = store.load_cmvn()
    if args.cmvn_feat_dir:
        cmvn_store = FeatureStore(Path(args.cmvn_feat_dir).expanduser())
        mean, std = cmvn_store.load_cmvn()
    crop_frames = int(args.crop_seconds * 100) if args.crop_seconds > 0 else None
    embs, order = embed_dataset(model, store, ids, mean, std,
                                batch_size=args.embed_batch_size,
                                crop_frames=crop_frames,
                                crop_from_start=bool(args.crop_from_start))
    labels = np.array([manifest.by_id[u]["speaker"] for u in order])

    res = evaluate_all(embs, labels)
    # 论文的 ACC 是「分类任务里预测正确的比例」，对应闭集分类头的 top-1；
    # evaluate_all 里的 acc 是「余弦最近邻」的开集识别准确率（一般更高），
    # 两个都报出来。
    spk2id = ckpt.get("spk2id") or {}
    if spk2id and getattr(model, "classifier", None) is not None:
        dev = next(model.parameters()).device
        with torch.no_grad():
            logits = model.classifier(torch.from_numpy(
                np.ascontiguousarray(embs, dtype=np.float32)).to(dev))
            pred = logits.argmax(dim=1).cpu().numpy()
        true = np.array([spk2id.get(s, -1) for s in labels])
        ok = (true >= 0) & (pred < len(spk2id))
        res["acc_cls"] = float((pred[ok] == true[ok]).mean() * 100) if ok.any() else float("nan")
    res["ckpt"] = str(args.ckpt)
    res["model"] = ckpt["model_name"]
    res["split"] = args.split
    res["tag"] = args.tag
    print(json.dumps(res, ensure_ascii=False, indent=2))
    if args.out:
        Path(args.out).expanduser().parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).expanduser().write_text(json.dumps(res, ensure_ascii=False, indent=2),
                                               encoding="utf-8")


if __name__ == "__main__":
    main()
