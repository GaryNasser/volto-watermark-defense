"""论文 Table VI 的近似实验：把受保护数据喂给「在干净数据上预训练」的说话人识别模型。

论文做法：先在干净 VoxCeleb1 上训练 ResNetSE / ERes2Net / CAM++，再把
CMU / FSC 的语音做成不可学习样本，喂给这些**没参与训练**的模型，看识别准确率还剩多少。
结论：Volto 能把预训练模型的准确率压到 20% 以下，而 SN / CUDA 等基线压不下去。

这里的设置：没有 CMU / FSC 数据集，只训练 TDNN / ECAPA。
  * 用 VoxCeleb1 的 **test split**（模型训练时没见过）做受保护样本；
  * Stage-1 的结果直接复用缓存里已经算好的部分（stage1_test 缓存），
    避免每个样本 11 秒的 ACO 搜索；
  * 受测模型换成我们自己的 TDNN / ECAPA（干净数据训练）。

用法：
    python -m volto.scripts.eval_pretrained_transfer --n 161
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from ..data.feats import FeatureStore
from ..data.manifest import SpeakerManifest
from ..embed import embed_dataset, load_model
from ..eval import evaluate_all


def read_wav(path):
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    return wav


def flat_cache_ids(cache_dir: Path):
    """verify_watermark 用的扁平缓存：<cache>/<utt_id>.wav

    utt_id 形如 "<spk>/<file>.wav"，缓存里把 "/" 换成了 "__"。
    """
    if not cache_dir.exists():
        return []
    out = []
    for p in sorted(cache_dir.glob("*.wav")):
        out.append(p.name[:-len(".wav")].replace("__", "/", 1) + ".wav")
    return out


def build_speaker_cache(flat_cache: Path, out_cache: Path):
    """把扁平缓存整理成 ProtectPipeline 期望的 <cache>/<speaker>/<audio stem>.wav。"""
    made = 0
    for p in sorted(flat_cache.glob("*.wav")):
        key = p.name[:-len(".wav")]
        spk, _, rest = key.partition("__")
        dst = out_cache / spk / (rest + ".wav")
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            try:
                os.symlink(p.resolve(), dst)
            except OSError:
                shutil.copy2(p, dst)
            made += 1
    return made


def write_subset_manifest(out_dir: Path, rows, src_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "manifest.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    sp = src_dir / "splits.json"
    if sp.exists():
        shutil.copy2(sp, out_dir / "splits.json")


def build_clean_subset(manifest, ids, out_dir: Path):
    """干净音频的子集（硬链接），作为准确率参照。"""
    rows = []
    for u in ids:
        r = manifest.by_id[u]
        src = manifest.audio_path(u)
        rel = Path(r["audio"]).name
        dst = out_dir / "audio" / r["speaker"] / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
        rows.append({"utt_id": u, "speaker": r["speaker"],
                     "audio": f"audio/{r['speaker']}/{rel}",
                     "text": r.get("text", ""), "split": r.get("split", "")})
    write_subset_manifest(out_dir, rows, manifest.dir)
    return rows


def build_protected_subset(manifest, ids, out_dir: Path, method, surrogate_ckpt,
                           cmvn_feat_dir, stage1_cache):
    """用 ProtectPipeline 造受保护子集（Stage-1 走缓存，命中即免费）。"""
    from ..config import load_config
    from ..protect.pipeline import ProtectPipeline
    from ..protect.surrogate import SurrogateSpeakerModel, load_cmvn_from_feat_dir

    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cmvn = load_cmvn_from_feat_dir(cmvn_feat_dir)
    surrogate = SurrogateSpeakerModel(Path(surrogate_ckpt).expanduser(), device, cmvn=cmvn)
    pipe = ProtectPipeline(manifest, out_dir, cfg, surrogate=surrogate,
                           device=device, stage1_cache=stage1_cache)
    pipe.run(ids, method=method, stage1=True)
    return pipe


def build_baseline_subset(manifest, ids, out_dir: Path, method, surrogate_ckpt,
                          cmvn_feat_dir, steps=100, per_class=8, noise_seconds=0.5,
                          taps=51):
    """SN / CUDA 基线的子集（扰动按类学习，逐条施加）。"""
    from ..baselines.noise_baselines import (apply_cuda, apply_sn,
                                             learn_cuda_filters,
                                             learn_error_max_noise)
    from ..protect.surrogate import SurrogateSpeakerModel, load_cmvn_from_feat_dir

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sur = SurrogateSpeakerModel(Path(surrogate_ckpt).expanduser(), device,
                                cmvn=load_cmvn_from_feat_dir(cmvn_feat_dir))
    spk2id = sur.ckpt.get("spk2id", manifest.speaker2id)

    by_spk = {}
    for u in ids:
        by_spk.setdefault(manifest.by_id[u]["speaker"], []).append(u)
    crop = int(3.0 * 16000)
    wavs_by_class = {}
    for spk, uids in by_spk.items():
        if spk not in spk2id:
            continue
        rows = []
        for u in uids[:per_class]:
            w = read_wav(manifest.audio_path(u))
            if len(w) < crop:
                w = np.pad(w, (0, crop - len(w)))
            rows.append(w[:crop])
        if rows:
            wavs_by_class[spk2id[spk]] = torch.from_numpy(np.stack(rows))
    print(f"[baseline] 参与学习的类别数：{len(wavs_by_class)}")
    if method == "sn":
        artifacts = learn_error_max_noise(sur, wavs_by_class,
                                          length_samples=int(noise_seconds * 16000),
                                          steps=steps, device=device)
    else:
        artifacts = learn_cuda_filters(sur, wavs_by_class, taps=taps, steps=steps,
                                       device=device, objective="min")

    out_dir.mkdir(parents=True, exist_ok=True)
    rows_out = []
    for u in ids:
        r = manifest.by_id[u]
        spk = r["speaker"]
        wav = read_wav(manifest.audio_path(u))
        if spk in spk2id and spk2id[spk] in artifacts:
            art = artifacts[spk2id[spk]]
            out = apply_sn(wav, art, position="start") if method == "sn" \
                else apply_cuda(wav, art)
        else:
            out = wav
        rel = Path(r["audio"]).name
        dest = out_dir / "audio" / spk / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(dest), np.clip(out, -1.0, 1.0), 16000, subtype="PCM_16")
        rows_out.append({"utt_id": u, "speaker": spk,
                         "audio": f"audio/{spk}/{rel}",
                         "text": r.get("text", ""), "split": r.get("split", "")})
    write_subset_manifest(out_dir, rows_out, manifest.dir)
    return rows_out


def precompute(data_dir: Path, feat_dir: Path):
    if (feat_dir / "index.json").exists():
        return
    cmd = (f"{sys.executable} -m volto.scripts.precompute --data-dir {data_dir} "
           f"--feat-dir {feat_dir}")
    print(f"$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, cwd=str(Path(__file__).resolve().parents[2]),
                   check=True)


def eval_model(ckpt_path, data_dir: Path, feat_dir: Path, cmvn_feat_dir: Path,
               split="test", gallery=None):
    """返回 (指标, embeddings, labels)。

    gallery: (embs, labels) —— 论文 Table VI 的口径是「用**干净**样本做注册，
    再拿**受保护**样本去识别」，所以这里额外算一个「对干净注册集的 1-NN 准确率」。
    """
    manifest = SpeakerManifest(data_dir)
    store = FeatureStore(feat_dir)
    ids = [u for u in manifest.utts(split) if u in store]
    model, ckpt = load_model(str(ckpt_path))
    cmvn_store = FeatureStore(cmvn_feat_dir)
    mean, std = cmvn_store.load_cmvn()
    embs, order = embed_dataset(model, store, ids, mean, std)
    labels = np.array([manifest.by_id[u]["speaker"] for u in order])
    res = evaluate_all(embs, labels)
    spk2id = ckpt.get("spk2id") or {}
    if spk2id and getattr(model, "classifier", None) is not None:
        with torch.no_grad():
            logits = model.classifier(torch.from_numpy(
                np.ascontiguousarray(embs, dtype=np.float32)).to(next(model.parameters()).device))
            pred = logits.argmax(dim=1).cpu().numpy()
        true = np.array([spk2id.get(s, -1) for s in labels])
        ok = (true >= 0) & (pred < len(spk2id))
        res["acc_cls"] = float((pred[ok] == true[ok]).mean() * 100) if ok.any() else float("nan")
    if gallery is not None:
        gemb, glab = gallery
        gn = np.linalg.norm(gemb, axis=1, keepdims=True)
        pn = np.linalg.norm(embs, axis=1, keepdims=True)
        sim = (embs / np.maximum(pn, 1e-9)) @ (gemb / np.maximum(gn, 1e-9)).T
        nn = sim.argmax(axis=1)
        res["acc_vs_clean_gallery"] = float((glab[nn] == labels).mean() * 100)
    return res, embs, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="~/data/volto/VoxCeleb1")
    ap.add_argument("--data-root", default="~/data/volto")
    ap.add_argument("--feat-root", default="~/data/volto/features")
    ap.add_argument("--flat-stage1-cache", default="~/data/volto/cache/stage1_test")
    ap.add_argument("--surrogate-ckpt", default="~/data/volto/runs/lstm_sv_clean_closed/best.pt")
    ap.add_argument("--cmvn-feat-dir", default="~/data/volto/features/VoxCeleb1_clean")
    ap.add_argument("--ckpts", nargs="+",
                    default=["~/data/volto/runs/tdnn_clean_closed/best.pt",
                             "~/data/volto/runs/ecapa_clean_closed/best.pt"])
    ap.add_argument("--methods", nargs="+", default=["clean", "stage1", "sn", "cuda",
                                                     "volto_plus"])
    ap.add_argument("--n", type=int, default=161)
    ap.add_argument("--work-dir", default="~/data/volto/transfer")
    ap.add_argument("--feat-prefix", default="transfer_")
    ap.add_argument("--out", default="results/transfer_pretrained.json")
    args = ap.parse_args()

    data_root = Path(args.data_root).expanduser()
    feat_root = Path(args.feat_root).expanduser()
    work = Path(args.work_dir).expanduser()
    work.mkdir(parents=True, exist_ok=True)

    manifest = SpeakerManifest(Path(args.data_dir).expanduser())
    cached = set(flat_cache_ids(Path(args.flat_stage1_cache).expanduser()))
    test_ids = manifest.utts("test")
    ids = [u for u in test_ids if u in cached][: args.n]
    print(f"[transfer] 可用样本 {len(ids)} 条（test split 且 Stage-1 已缓存）")
    if not ids:
        print("[transfer] 没有可用的缓存样本，退出")
        return

    spk_cache = data_root / "cache" / "stage1_test_by_spk"
    made = build_speaker_cache(Path(args.flat_stage1_cache).expanduser(), spk_cache)
    print(f"[transfer] Stage-1 缓存整理：新建 {made} 个软链接 -> {spk_cache}")

    results = {}
    galleries = {}
    # 先把「干净」版本建好并算注册集（论文 Table VI 的注册用干净样本）
    for method in args.methods:
        out_dir = work / method
        feat_dir = feat_root / (args.feat_prefix + method)
        if method == "clean":
            build_clean_subset(manifest, ids, out_dir)
            precompute(out_dir, feat_dir)
            for ck in args.ckpts:
                ck = Path(ck).expanduser()
                if not ck.exists():
                    continue
                r, embs, labels = eval_model(ck, out_dir, feat_dir,
                                             Path(args.cmvn_feat_dir).expanduser())
                galleries[ck.parent.name] = (embs, labels)
                results.setdefault("clean", {})[ck.parent.name] = r

    for method in args.methods:
        if method == "clean":
            continue
        out_dir = work / method
        feat_dir = feat_root / (args.feat_prefix + method)
        if method in ("stage1", "volto_plus"):
            build_protected_subset(manifest, ids, out_dir,
                                   method="none" if method == "stage1" else "volto_plus",
                                   surrogate_ckpt=args.surrogate_ckpt,
                                   cmvn_feat_dir=args.cmvn_feat_dir,
                                   stage1_cache=str(spk_cache))
        else:
            build_baseline_subset(manifest, ids, out_dir, method=method,
                                  surrogate_ckpt=args.surrogate_ckpt,
                                  cmvn_feat_dir=args.cmvn_feat_dir)
        precompute(out_dir, feat_dir)
        results[method] = {}
        for ck in args.ckpts:
            ck = Path(ck).expanduser()
            if not ck.exists():
                print(f"[skip] 缺少 checkpoint {ck}")
                continue
            r, _, _ = eval_model(ck, out_dir, feat_dir,
                                 Path(args.cmvn_feat_dir).expanduser(),
                                 gallery=galleries.get(ck.parent.name))
            results[method][ck.parent.name] = r
            print(f"[transfer] {method:11s} {ck.parent.name:28s} "
                  f"ACC(1-NN)={r.get('acc'):.2f}%  ACC(闭集)={r.get('acc_cls', float('nan')):.2f}%"
                  f"  ACC(对干净注册集)={r.get('acc_vs_clean_gallery', float('nan')):.2f}%",
                  flush=True)

    out = Path(__file__).resolve().parents[2] / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"n": len(ids), "results": results},
                               ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] -> {out}")


if __name__ == "__main__":
    main()
