"""论文 Table VI：把 CMU Arctic / FSC 的受保护语音喂给「在干净 Vox 上预训练」的
说话人模型（ResNetSE / ERes2Net / CAM++），看识别准确率还剩多少。

口径：
  * 模型：clean Vox 上训练的 Table II checkpoint，不微调；
  * 注册：每个说话人取一半干净样本做 gallery；
  * 查询：同一说话人另一半样本的对应版本（clean / 各方法受保护）；
  * 指标：查询 embedding 对干净 gallery 的余弦 1-NN 说话人识别准确率。
论文的「enroll 20,000 clean examples」按 CMU+FSC 两数据集合计解释。

用法：
    python -m volto.scripts.eval_table6 --dataset cmu \
        --models resnetse eres2net campplus \
        --out results/full/table6_cmu.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..data.feats import FeatureStore
from ..data.manifest import SpeakerManifest
from ..embed import embed_dataset, load_model

DS = {"vox": "VoxCeleb1", "cmu": "CMU_Arctic", "fsc": "FluentSpeechCommands"}
METHODS = ["clean", "cuda", "sn", "emn", "rue", "tue", "wavefuzz",
           "volto_plus", "volto_star"]


def split_gallery_query(ids, manifest):
    """每个说话人一半注册、一半查询（按 utt_id 排序后交替）。"""
    by_spk = {}
    for u in ids:
        by_spk.setdefault(manifest.by_id[u]["speaker"], []).append(u)
    gal, qry = [], []
    for spk in sorted(by_spk):
        us = sorted(by_spk[spk])
        gal.extend(us[0::2])
        qry.extend(us[1::2])
    return gal, qry


def nn_acc(qemb, qlab, gemb, glab):
    qn = qemb / np.maximum(np.linalg.norm(qemb, axis=1, keepdims=True), 1e-9)
    gn = gemb / np.maximum(np.linalg.norm(gemb, axis=1, keepdims=True), 1e-9)
    sim = qn @ gn.T
    pred = np.asarray(glab)[sim.argmax(axis=1)]
    return float((pred == np.asarray(qlab)).mean() * 100.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cmu", choices=sorted(DS))
    ap.add_argument("--models", nargs="+",
                    default=["resnetse", "eres2net", "campplus"])
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--data-root", default="~/data/volto")
    ap.add_argument("--feat-root", default="~/data/volto/features")
    ap.add_argument("--run-root", default="~/data/volto/runs")
    ap.add_argument("--cmvn-feat-dir", default="~/data/volto/features/VoxCeleb1_clean")
    ap.add_argument("--n", type=int, default=20000,
                    help="每数据集最多用多少条（0 = 全部）")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    ds = DS[args.dataset]
    data_root = Path(args.data_root).expanduser()
    feat_root = Path(args.feat_root).expanduser()
    run_root = Path(args.run_root).expanduser()
    clean_dir = data_root / ds
    clean_feat = feat_root / f"{ds}_clean"
    if not (clean_dir / "manifest.jsonl").exists():
        raise SystemExit(f"缺少 {clean_dir}")
    clean_manifest = SpeakerManifest(clean_dir)
    clean_store = FeatureStore(clean_feat)
    cmvn_store = FeatureStore(Path(args.cmvn_feat_dir).expanduser())
    mean, std = cmvn_store.load_cmvn()

    results = {}
    for model_name in args.models:
        ckpt = run_root / f"{model_name}_clean_vox/best.pt"
        if not ckpt.exists():
            print(f"[skip] {ckpt} 不存在")
            continue
        model, _ = load_model(str(ckpt))
        for method in args.methods:
            if method == "clean":
                q_dir, q_feat = clean_dir, clean_feat
            else:
                q_dir = data_root / f"{ds}_{method}"
                q_feat = feat_root / f"{ds}_{method}"
            if not (q_dir / "manifest.jsonl").exists() or not (q_feat / "index.json").exists():
                print(f"[skip] {q_dir.name} 数据集/特征不存在")
                continue
            q_manifest = SpeakerManifest(q_dir)
            q_store = FeatureStore(q_feat)
            ids = [u for u in q_manifest.utts("train") if u in q_store and u in clean_store]
            if args.n and len(ids) > args.n:
                rng = np.random.RandomState(42)
                idx = rng.choice(len(ids), size=args.n, replace=False)
                ids = [ids[i] for i in sorted(idx)]
            gal_ids, qry_ids = split_gallery_query(ids, q_manifest)
            if not gal_ids or not qry_ids:
                continue
            gemb, gorder = embed_dataset(model, clean_store, gal_ids, mean, std)
            qemb, qorder = embed_dataset(model, q_store, qry_ids, mean, std)
            glab = [q_manifest.by_id[u]["speaker"] for u in gorder]
            qlab = [q_manifest.by_id[u]["speaker"] for u in qorder]
            acc = nn_acc(qemb, qlab, gemb, glab)
            results.setdefault(model_name, {})[method] = {
                "acc": acc, "n_query": len(qry_ids), "n_gallery": len(gal_ids),
            }
            print(f"[{model_name}/{method}] ACC={acc:.2f}% "
                  f"({len(qry_ids)} query / {len(gal_ids)} gallery)", flush=True)
        del model
        torch.cuda.empty_cache()

    out = Path(args.out) if args.out else (Path("results/full") / f"table6_{args.dataset}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] -> {out}")


if __name__ == "__main__":
    main()
