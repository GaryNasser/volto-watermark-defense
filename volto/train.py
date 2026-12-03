"""说话人识别训练脚本（论文口径）。

超参：Adam lr 5e-4、weight decay 1e-5、warmup 5 epoch、
      学习率在 5e-6 ~ 5e-4 之间调度（warmup 后 cosine 衰减）。
数据：VoxCeleb1（或受保护变体），train split 的说话人做闭集分类。
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data.feats import FeatureStore
from .data.manifest import (ManifestDataset, SpeakerManifest, collate_train,
                            collate_with_lengths)
from .models.registry import build_model, num_params


def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_scheduler(optimizer, warmup_steps, total_steps, min_lr, max_lr):
    """warmup 线性升到 max_lr，之后 cosine 降到 min_lr。"""

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        return min_lr / max_lr + (1 - min_lr / max_lr) * 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


class LengthGroupedBatches(torch.utils.data.Sampler):
    """按长度排序后分桶成 batch（batch 内部再打乱顺序）。

    整条语音训练时，VoxCeleb1 的片段长 3~24 s；不分组的话每个 batch 都要
    pad 到最长的一条，显存和算力都浪费在 padding 上。
    """

    def __init__(self, lengths, batch_size, seed=0, jitter=50):
        self.lengths = list(lengths)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.jitter = int(jitter)
        self.epoch = 0

    def __len__(self):
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        rng = np.random.RandomState(self.seed + 1000 * self.epoch)
        self.epoch += 1
        order = np.argsort(np.asarray(self.lengths) + rng.rand(len(self.lengths)) * self.jitter)
        batches = [order[i:i + self.batch_size].tolist()
                   for i in range(0, len(order), self.batch_size)]
        rng.shuffle(batches)
        return iter(batches)


@torch.no_grad()
def evaluate_cls(model, loader, device):
    """在验证集上算：分类准确率 + （中心化后的）embedding EER / 识别准确率。

    模型选择用 **EER**（说话人验证的正规指标），分类准确率只作参考：
    闭集 50 分类的准确率与 embedding 质量并不等价，早停用分类准确率会选错模型。
    """
    from .eval import evaluate_all

    model.eval()
    correct = total = 0
    embs, labels = [], []
    for feats, labs, _, lens in loader:
        feats = feats.to(device, non_blocking=True)
        labs = labs.to(device, non_blocking=True)
        lens = lens.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(feats, lens)
            e = model.embed(feats, lens)
        pred = logits.argmax(dim=1)
        correct += (pred == labs).sum().item()
        total += labs.numel()
        embs.append(e.float().cpu().numpy())
        labels.append(labs.cpu().numpy())
    model.train()
    cls_acc = correct / max(total, 1)
    if not embs:
        return cls_acc, float("nan"), float("nan")
    E = np.concatenate(embs, axis=0)
    L = np.concatenate(labels, axis=0)
    m = evaluate_all(E, L)
    return cls_acc, m["eer"], m["acc"]


def train(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_dir = Path(args.data_dir).expanduser()
    feat_dir = Path(args.feat_dir).expanduser()
    manifest = SpeakerManifest(data_dir, splits_name=args.splits_name)

    store = FeatureStore(feat_dir)
    if len(store) == 0:
        raise SystemExit(f"特征库为空：{feat_dir}，请先跑 scripts/precompute.py")

    train_ids = manifest.utts("train")
    # 只保留特征库中存在的 utt
    train_ids = [u for u in train_ids if u in store]
    # 分类头的类别 = train split 出现的说话人（论文的闭集训练协议）
    train_speakers = sorted({manifest.by_id[u]["speaker"] for u in train_ids})
    spk2id = {s: i for i, s in enumerate(train_speakers)}

    # 验证集：从训练说话人的 utterance 里留出 10% 做早停/选模型。
    # 官方 test split 全是未见说话人（开集），不能直接做闭集分类早停，
    # 最终 EER/ACC 由 scripts/eval_speaker.py 在 test split 上算。
    rng = np.random.RandomState(args.seed)
    order = list(range(len(train_ids)))
    rng.shuffle(order)
    n_val = max(1, int(0.1 * len(train_ids)))
    val_idx = set(order[:n_val])
    val_ids = [train_ids[i] for i in sorted(val_idx)]
    train_ids = [u for i, u in enumerate(train_ids) if i not in val_idx]
    print(f"train {len(train_ids)} utt / {len(train_speakers)} spk | "
          f"val {len(val_ids)} utt（训练说话人留出，用于早停）")

    mean, std = store.load_cmvn()
    # crop_seconds <= 0 -> 用**整条**语音训练（不裁剪）
    crop_frames = int(args.crop_seconds * 100) if args.crop_seconds and args.crop_seconds > 0 else None

    # ---- 水印锚定裁剪 ----
    # 论文的水印是「第 i 个时间区间里的一段说话人专属高斯噪声」，位置由说话人
    # 序号决定。VoxCeleb1 的片段长 3~24 s（均值 8.1 s），3 s 的随机裁剪只有
    # 约 1% 的概率盖到水印段 -> 模型训练时基本看不到水印，学不到
    # 「图案 -> 说话人」的绑定，Table III 的 WM 列就测不出来。
    # 这里把裁剪窗口**锚定**到该说话人的水印槽位（保护端和训练端用同一个
    # trigger_position 公式），保证每条训练样本都含有水印段。
    # 所有方法（clean / 基线 / Volto）用同一套规则，Table II 的对比才公平。
    crop_anchor = None
    anchor_fixed = False
    if args.anchor_crop == "window":
        # 「窗口锚定」裁剪：窗口固定从波形开头开始。
        # 配合保护端的「窗口锚定」触发位置，同一说话人的水印在每条训练样本里
        # 都落在**同一个帧位置**，模型才能把「图案出现在这个位置」当成说话人标签。
        # 用 anchor_fixed 的机制实现：返回 (anchor_margin, 1) -> 起点 s = 0。
        anchor_fixed = True

        def crop_anchor(speaker, length, _m=400):
            return _m, 1
    elif args.anchor_crop != "none":
        from .protect.watermark_td import trigger_position
        proto = manifest.protocol_speakers()
        spk2proto = {s: i for i, s in enumerate(proto)}
        n_proto = len(proto)
        tlen = int(round(args.trigger_seconds * 16000))
        anchor_fixed = (args.anchor_crop == "watermark_fixed")

        def crop_anchor(speaker, length, _tlen=tlen):
            i = spk2proto.get(speaker)
            if i is None:
                return None
            tl = max(1, min(_tlen, length))
            pos = trigger_position(length, i, n_proto, tl)
            return pos, tl

    # 测试集始终用**干净**特征库：论文的设定是"训练集被保护、测试集保持干净"，
    # 不可学习样本的破坏力正体现在模型学到了捷径后无法泛化到干净测试集。
    test_data_dir = Path(args.test_data_dir).expanduser() if args.test_data_dir else data_dir
    test_feat_dir = Path(args.test_feat_dir).expanduser() if args.test_feat_dir else feat_dir
    test_manifest = SpeakerManifest(test_data_dir, splits_name=args.splits_name)
    test_store = FeatureStore(test_feat_dir)

    train_ds = ManifestDataset(store, manifest, train_ids, mean, std, crop_frames,
                               train=True, spk2id=spk2id, crop_anchor=crop_anchor,
                               anchor_fixed=anchor_fixed)
    val_ds = ManifestDataset(store, manifest, val_ids, mean, std, None,
                             train=False, spk2id=spk2id)

    if crop_frames is None:
        # 整条语音训练：按长度分桶成 batch，避免 padding 浪费算力
        # （VoxCeleb1 的片段长 3~24 s，不分桶的话最长的 batch 会把显存吃光）。
        lengths = [train_ds.store.get(u).shape[0] for u in train_ds.utt_ids]
        sampler = LengthGroupedBatches(lengths, args.batch_size, seed=args.seed)
        train_loader = DataLoader(train_ds, batch_sampler=sampler,
                                  num_workers=args.num_workers,
                                  collate_fn=collate_with_lengths, pin_memory=True)
    else:
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                                  num_workers=args.num_workers, collate_fn=collate_train,
                                  drop_last=True, pin_memory=True)
    # 验证集是**整条语音**（不裁剪）。2D-conv 模型（Res2Net/ERes2Net）在
    # 长音频 + 大 batch 下会 OOM，所以验证 batch 上限收到 8。
    val_loader = DataLoader(val_ds, batch_size=min(8, args.batch_size), shuffle=False,
                            num_workers=args.num_workers, collate_fn=collate_with_lengths)

    model = build_model(args.model, num_mel_bins=80, num_classes=len(spk2id)).to(device)
    print(f"model={args.model} params={num_params(model) / 1e6:.2f}M classes={len(spk2id)}")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = max(1, len(train_loader))
    sched = build_scheduler(opt, args.warmup_epochs * steps_per_epoch,
                            args.epochs * steps_per_epoch,
                            args.min_lr, args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")

    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"
    best = {"acc": -1.0, "eer": None, "epoch": -1}
    start = time.time()
    epoch = -1

    for epoch in range(args.epochs):
        model.train()
        tot_loss, tot_n, tot_correct = 0.0, 0, 0
        for batch in train_loader:
            if len(batch) == 4:
                feats, labels, _, lens = batch
                lens = lens.to(device, non_blocking=True)
            else:
                feats, labels, _ = batch
                lens = None
            feats = feats.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16,
                                enabled=args.amp and device.type == "cuda"):
                logits = model(feats, lens)
                loss = F.cross_entropy(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot_loss += loss.item() * labels.numel()
            tot_correct += (logits.argmax(1) == labels).sum().item()
            tot_n += labels.numel()
        train_loss = tot_loss / max(tot_n, 1)
        train_acc = tot_correct / max(tot_n, 1)
        val_acc, val_eer, val_idacc = evaluate_cls(model, val_loader, device)
        rec = {"epoch": epoch, "lr": sched.get_last_lr()[0], "loss": train_loss,
               "train_acc": train_acc, "val_acc": val_acc, "val_eer": val_eer,
               "val_id_acc": val_idacc, "elapsed": time.time() - start}
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(f"epoch {epoch:3d} lr {rec['lr']:.2e} loss {train_loss:.4f} "
              f"train_acc {train_acc:.4f} val_cls {val_acc:.4f} "
              f"val_eer {val_eer:.2f} val_id {val_idacc:.4f}", flush=True)

        # 模型选择：验证集 EER 越低越好
        if val_eer == val_eer and (best["eer"] is None or val_eer < best["eer"]):
            best = {"acc": val_acc, "eer": val_eer, "epoch": epoch}
            torch.save({"model": model.state_dict(), "model_name": args.model,
                        "num_classes": len(spk2id), "spk2id": spk2id,
                        "epoch": epoch, "val_acc": val_acc, "val_eer": val_eer},
                       out_dir / "best.pt")
        if epoch - best["epoch"] >= args.patience:
            print(f"early stop at epoch {epoch} (best {best})")
            break

    torch.save({"model": model.state_dict(), "model_name": args.model,
                "num_classes": len(spk2id), "spk2id": spk2id,
                "epoch": args.epochs, "val_acc": best["acc"], "val_eer": best["eer"]},
               out_dir / "last.pt")
    # 完成标记：训练正常跑完（含 early stop）才写。外层脚本靠它区分
    # 「训练完成」和「中途被杀、只剩半截 best.pt」。
    (out_dir / "TRAINED").write_text(json.dumps(
        {"epochs": args.epochs, "last_epoch": epoch,
         "best_epoch": best["epoch"], "best_val_eer": best["eer"],
         "early_stop": bool(epoch - best["epoch"] >= args.patience)},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] best val_eer={best['eer']} @ epoch {best['epoch']} -> {out_dir}")

    # ---- 训练结束：在**干净**测试集上评测（论文口径） ----
    if args.eval_test and len(test_store):
        from .embed import embed_dataset
        from .eval import evaluate_all
        ck = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
        model = build_model(args.model, num_mel_bins=80, num_classes=len(spk2id)).to(device)
        model.load_state_dict(ck["model"])
        model.eval()
        test_ids = [u for u in test_manifest.utts("test") if u in test_store]
        # CMVN 用**训练集**的统计量（论文口径：CMVN 是训练系统的一部分，
        # 训练和测试用同一套归一化，保证干净测试特征的分布与训练一致。
        # 性能下降就分不清是"学捷径"还是"归一化不匹配"）。
        tmean, tstd = mean, std
        embs, order = embed_dataset(model, test_store, test_ids, tmean, tstd)
        labels = np.array([test_manifest.by_id[u]["speaker"] for u in order])
        metrics = evaluate_all(embs, labels)
        metrics.update({"model": args.model, "ckpt": str(out_dir / "best.pt"),
                        "n_test": len(test_ids)})
        (out_dir / "eval.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2),
                                            encoding="utf-8")
        print(f"[test-clean] EER={metrics['eer']:.2f}%  ACC={metrics['acc']:.2f}%  "
              f"({metrics['n']} utt / {metrics['n_speakers']} spk)")


def build_argparser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="tdnn",
                    choices=["tdnn", "ecapa", "resnetse", "res2net", "eres2net",
                             "campplus", "lstm_sv"])
    ap.add_argument("--data-dir", default="~/data/volto/VoxCeleb1")
    ap.add_argument("--feat-dir", default="~/data/volto/features/VoxCeleb1_clean")
    ap.add_argument("--test-data-dir", default=None,
                    help="干净测试集的 manifest 目录（默认同 --data-dir）")
    ap.add_argument("--test-feat-dir", default=None,
                    help="干净测试集的特征库（默认同 --feat-dir）")
    ap.add_argument("--splits-name", default="splits.json")
    ap.add_argument("--out-dir", default="~/data/volto/runs/tdnn_clean")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--min-lr", type=float, default=5e-6)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--warmup-epochs", type=int, default=5)
    ap.add_argument("--crop-seconds", type=float, default=3.0)
    ap.add_argument("--anchor-crop", default="watermark",
                    choices=["watermark", "watermark_fixed", "window", "none"],
                    help="裁剪窗口是否锚定到说话人的水印槽位："
                         "watermark=随机偏移；watermark_fixed=水印段固定落在同一帧位置；"
                         "window=窗口固定从波形开头开始；"
                         "none=全句随机裁（旧口径）")
    ap.add_argument("--trigger-seconds", type=float, default=0.1,
                    help="水印段长度（秒），用于锚定裁剪；需与保护端一致")
    ap.add_argument("--num-workers", type=int, default=3)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--eval-test", type=int, default=1)
    return ap


if __name__ == "__main__":
    args = build_argparser().parse_args()
    args.amp = bool(args.amp)
    train(args)
