"""从 checkpoint 提取说话人 embedding（用于评测、辅助模型相似度、水印验证）。"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data.feats import FeatureStore
from .data.manifest import SpeakerManifest, collate_eval
from .models.registry import build_model
from torch.utils.data import DataLoader


def load_model(ckpt_path, device=None):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(ckpt["model_name"], num_mel_bins=80, num_classes=ckpt["num_classes"])
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model, ckpt


@torch.no_grad()
def embed_dataset(model, store, utt_ids, mean=None, std=None, batch_size=32,
                  num_workers=3, device=None, show_every=0, crop_frames=None,
                  crop_from_start=False):
    """返回 (N, D) embedding 与 (N,) 顺序一致的 utt_id 列表。

    crop_frames: 若给定，评测时取定长片段（与训练的裁剪长度一致）。
        模型是用 3 s 随机裁剪训练的，整条音频（含长静音）喂进去时统计池化
        的输入分布和训练时不一致，embedding 质量会明显下降，所以评测默认
        也用同样的定长片段（取居中位置，确定性）。
    crop_from_start: True 时从**开头**裁（用于「训练裁剪固定从波形开头开始」
        的变体，与训练视图一致），默认 False（居中裁）。
    """
    device = device or next(model.parameters()).device
    embs, order = [], []
    buf_feats, buf_uid = [], []

    def flush():
        if not buf_feats:
            return
        maxlen = max(f.shape[0] for f in buf_feats)
        batch = torch.zeros(len(buf_feats), maxlen, buf_feats[0].shape[1])
        lengths = torch.zeros(len(buf_feats), dtype=torch.long)
        for i, f in enumerate(buf_feats):
            batch[i, : f.shape[0]] = torch.from_numpy(np.ascontiguousarray(f))
            lengths[i] = f.shape[0]
        batch = batch.to(device)
        lengths = lengths.to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            e = model.embed(batch, lengths)
        embs.append(e.float().cpu().numpy())
        order.extend(buf_uid)
        buf_feats.clear()
        buf_uid.clear()

    for i, uid in enumerate(utt_ids):
        f = store.get(uid)
        # CMVN：(f - mean) / std，逐 mel 维。mean/std 是两个独立数组；
        # 写成 (f - mean[0]) / mean[1] 会把整段特征减去一个常数再除以负数，
        # tdnn clean 的 test EER 会从 7.8% 抬到 26.0%。
        if mean is not None and std is not None:
            f = (f - mean) / std
        if crop_frames:
            n = f.shape[0]
            if n >= crop_frames:
                s = 0 if crop_from_start else (n - crop_frames) // 2   # 确定性
                f = f[s:s + crop_frames]
            else:
                reps = int(np.ceil(crop_frames / max(n, 1)))
                f = np.tile(f, (reps, 1))[:crop_frames]
        buf_feats.append(f)
        buf_uid.append(uid)
        if len(buf_feats) == batch_size:
            flush()
            if show_every and (i + 1) % show_every == 0:
                print(f"  embed {i + 1}/{len(utt_ids)}", flush=True)
    flush()
    return np.concatenate(embs, axis=0), order


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", default="~/data/volto/VoxCeleb1")
    ap.add_argument("--feat-dir", default="~/data/volto/features/VoxCeleb1_clean")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    manifest = SpeakerManifest(Path(args.data_dir).expanduser())
    store = FeatureStore(Path(args.feat_dir).expanduser())
    ids = [u for u in manifest.utts(args.split) if u in store]
    model, _ = load_model(args.ckpt)
    mean, std = store.load_cmvn()
    embs, order = embed_dataset(model, store, ids, mean, std)
    out = args.out or (Path(args.ckpt).expanduser().parent / f"emb_{args.split}.npz")
    np.savez(out, embeddings=embs, utt_ids=np.array(order),
             labels=np.array([manifest.by_id[u]["speaker"] for u in order]))
    print(f"saved {embs.shape} -> {out}")


if __name__ == "__main__":
    main()
