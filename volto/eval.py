"""评测指标：EER、开集识别 ACC。

EER 和 ACC 按以下口径计算：
  * embedding = 去掉最后一层分类 FC 的编码器输出，余弦相似度比较；
  * **均值中心化**：说话人 embedding 有一个很大的常量分量（BN+ReLU 之后
    所有 utterance 的方向都差不多），直接算余弦会把同说话人/异说话人的差别
    淹没（同说话人 0.935，异说话人 0.895）。减去测试集 embedding 的均值再归一化后，
    同说话人/异说话人的余弦回到 0.34 vs -0.05，这是说话人验证里的标准做法；
  * ACC：每个测试说话人随机取 1 条注册，其余语音按余弦最近邻判定，报 top-1；
  * EER：用测试集构造同说话人/异说话人对，余弦打分后求 EER。
"""

import numpy as np


def center_normalize(embeddings):
    """减去全局均值并做 L2 归一化（消除 embedding 的常量分量）。"""
    emb = np.asarray(embeddings, dtype=np.float64)
    emb = emb - emb.mean(axis=0, keepdims=True)
    return emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9)


def _roc(scores, labels):
    """返回 (fpr, fnr, thresholds)，labels: 1=目标 0=非目标。"""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    order = np.argsort(-scores)
    scores, labels = scores[order], labels[order]
    tps = np.cumsum(labels)
    fps = np.cumsum(1 - labels)
    n_pos = max(int(labels.sum()), 1)
    n_neg = max(int((1 - labels).sum()), 1)
    tpr = np.concatenate([[0.0], tps / n_pos])
    fpr = np.concatenate([[0.0], fps / n_neg])
    thr = np.concatenate([[np.inf], scores])
    return fpr, 1.0 - tpr, thr


def compute_eer(scores, labels):
    """EER（%）。labels: 1=同说话人 0=异说话人。"""
    fpr, fnr, _ = _roc(scores, labels)
    idx = int(np.argmin(np.abs(fpr - fnr)))
    eer = (fpr[idx] + fnr[idx]) / 2
    return float(eer * 100)


def build_trials(labels, trials_per_speaker=20, seed=42):
    """构造 (scores, labels) 试验对：正样本=同说话人，负样本=异说话人。"""
    rng = np.random.RandomState(seed)
    labels = np.asarray(labels)
    uniq = np.unique(labels)
    scores, ys = [], []
    for spk in uniq:
        idx = np.where(labels == spk)[0]
        if len(idx) < 2:
            continue
        others = np.where(labels != spk)[0]
        if len(others) == 0:
            continue
        for _ in range(trials_per_speaker):
            a, b = rng.choice(idx, 2, replace=False)
            scores.append(0.0)
            ys.append(1)
            c = rng.choice(others)
            scores.append(0.0)
            ys.append(0)
    return np.asarray(scores), np.asarray(ys)


def evaluate_eer(embeddings, labels, trials_per_speaker=20, seed=42):
    """用 embedding 计算 EER（%）。"""
    labels = np.asarray(labels)
    norm = center_normalize(embeddings)
    rng = np.random.RandomState(seed)
    scores, ys = [], []
    uniq = np.unique(labels)
    for spk in uniq:
        idx = np.where(labels == spk)[0]
        others = np.where(labels != spk)[0]
        if len(idx) < 2 or len(others) == 0:
            continue
        for _ in range(trials_per_speaker):
            a, b = rng.choice(idx, 2, replace=False)
            scores.append(float(norm[a] @ norm[b]))
            ys.append(1)
            c = rng.choice(others)
            scores.append(float(norm[a] @ norm[c]))
            ys.append(0)
    return compute_eer(scores, ys)


def evaluate_identification_acc(embeddings, labels, n_enroll=1, seed=42,
                                 min_speakers=2):
    """开集识别 ACC（%）：每个说话人注册 n_enroll 条，其余按余弦最近邻判定。"""
    labels = np.asarray(labels)
    norm = center_normalize(embeddings)
    rng = np.random.RandomState(seed)
    uniq = np.unique(labels)
    enroll_idx, test_idx, enroll_lbl = [], [], []
    for spk in uniq:
        idx = np.where(labels == spk)[0]
        if len(idx) <= n_enroll:
            continue
        perm = rng.permutation(idx)
        enroll_idx.extend(perm[:n_enroll])
        test_idx.extend(perm[n_enroll:])
        enroll_lbl.extend([spk] * n_enroll)
    if len(np.unique(enroll_lbl)) < min_speakers:
        return float("nan")
    enroll_idx = np.array(enroll_idx)
    test_idx = np.array(test_idx)
    enroll_lbl = np.array(enroll_lbl)
    E = norm[enroll_idx]
    sims = norm[test_idx] @ E.T          # (n_test, n_spk)
    pred = enroll_lbl[sims.argmax(axis=1)]
    true = labels[test_idx]
    return float((pred == true).mean() * 100)


def evaluate_all(embeddings, labels, trials_per_speaker=20, n_enroll=1, seed=42):
    return {
        "eer": evaluate_eer(embeddings, labels, trials_per_speaker, seed),
        "acc": evaluate_identification_acc(embeddings, labels, n_enroll, seed),
        "n": int(len(labels)),
        "n_speakers": int(len(np.unique(labels))),
    }
