"""测量「说话人专属的水印图案」本身携带多少可分信息。

背景：论文说 Volto+ 的水印是「第 i 个时间位置的一段
说话人专属高斯噪声」，后门语义要求模型学到「图案 -> 说话人」的绑定。
如果这 50 个图案在模型真正看到的特征域（mel/Fbank）里几乎不可分，
那么「图案 -> 说话人」这条绑定就不可能成立，靠别的线索（例如位置）。

本脚本：
  1. 用与保护端完全相同的图案生成方式造出 50 个图案
     （class_trigger_pattern(i, tlen)，tlen = 0.1 s）；
  2. 计算它们的 mel/Fbank 特征（与 volto.data.feats.fbank_batch 同一套参数）；
  3. 用 MLP 做 5 折交叉验证分类，报告准确率与随机基线（1/50 = 2%）。

用法：
    python -m volto.scripts.probe_trigger_separability --trigger-seconds 0.1
"""

import argparse
import json

import numpy as np

from ..data.feats import fbank_batch
from ..protect.watermark_td import class_trigger_pattern, get_pattern, set_pattern_kind


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-speakers", type=int, default=50)
    ap.add_argument("--trigger-seconds", type=float, default=0.1)
    ap.add_argument("--sample-rate", type=int, default=16000)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--kind", default="white", choices=["white", "spectral"],
                    help="图案种类：white=纯白高斯；spectral=功率谱带说话人专属谱峰")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    set_pattern_kind(args.kind)
    tlen = int(round(args.trigger_seconds * args.sample_rate))
    pats = [get_pattern(i, tlen) for i in range(args.n_speakers)]
    wav = np.stack(pats).astype(np.float32)

    import torch
    t = torch.from_numpy(wav)
    fb = fbank_batch(t)                     # (N, frames, 80)
    X = fb.reshape(-1, fb.shape[-1]).numpy()  # (N*frames, 80)
    y = np.repeat(np.arange(args.n_speakers), fb.shape[1])

    # 每折按「说话人」分组划分，避免同一图案的相邻帧跨折泄漏
    n = args.n_speakers
    fold_of_speaker = np.arange(n) % args.folds
    fold = fold_of_speaker[y]

    from sklearn.model_selection import cross_val_score
    from sklearn.neural_network import MLPClassifier

    clf = MLPClassifier(hidden_layer_sizes=(64,), max_iter=800, random_state=0)

    # ---- 口径 1：按说话人分组留出（测试集里是**没见过的说话人**）----
    # 测试折里每折 10 个说话人 -> 随机基线 1/10 = 10%
    splits = []
    for k in range(args.folds):
        te = np.where(fold == k)[0]
        tr = np.where(fold != k)[0]
        splits.append((tr, te))
    scores_group = cross_val_score(clf, X, y, cv=splits, scoring="accuracy")
    acc_group = float(scores_group.mean())
    chance_group = args.folds / args.n_speakers   # 每折测试集里的说话人数 = n/folds

    # ---- 口径 2：帧级随机划分（同一说话人的其它帧进训练集）----
    # 这是后门场景真正关心的问题：模型训练时见过该说话人的**其它**样本，
    # 能不能把「这个图案」认成这个说话人。随机基线 1/50 = 2%
    rng = np.random.RandomState(0)
    idx = rng.permutation(len(y))
    n_fold = int(np.ceil(len(y) / args.folds))
    splits_rand = []
    for k in range(args.folds):
        te = idx[k * n_fold:(k + 1) * n_fold]
        tr = np.setdiff1d(idx, te, assume_unique=False)
        splits_rand.append((tr, te))
    scores_rand = cross_val_score(clf, X, y, cv=splits_rand, scoring="accuracy")
    acc_rand = float(scores_rand.mean())
    chance_rand = 1.0 / args.n_speakers

    out = {
        "kind": args.kind,
        "n_speakers": n, "trigger_seconds": args.trigger_seconds,
        "n_frames_per_pattern": int(fb.shape[1]), "n_feature_frames": int(X.shape[0]),
        "cv_accuracy_speaker_grouped": acc_group,
        "cv_std_speaker_grouped": float(scores_group.std()),
        "chance_speaker_grouped": chance_group,
        "cv_accuracy_frame_random": acc_rand,
        "cv_std_frame_random": float(scores_rand.std()),
        "chance_frame_random": chance_rand,
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    if args.out:
        from pathlib import Path
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[done] -> {p}")


if __name__ == "__main__":
    main()
