"""从 K 条受保护样本里估计说话人触发器，再拿它做冒充测试。

触发器位置按论文的公式定位。图案本身未知，就把 K 段按位置对齐、去均值后
平均：语音部分互相抵消，固定图案保留下来。

用法：
  python -m improvement.trigger_extraction \
    --victim-ckpt ~/data/volto/runs/ecapa_volto_plus/best.pt \
    --clean-ckpt ~/data/volto/runs/ecapa_clean/best.pt \
    --data-dir ~/data/volto/VoxCeleb1 \
    --cmvn-feat-dir ~/data/volto/features/VoxCeleb1_clean \
    --protected-dir ~/data/volto/VoxCeleb1_volto_plus \
    --ks 1 5 10 20 --out results/trigger_extraction.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from improvement.codec_roundtrip import apply_condition

from volto.data.feats import FeatureStore
from volto.data.manifest import SpeakerManifest
from volto.embed import load_model
from volto.protect.watermark_td import (
    class_trigger_pattern, set_pattern_kind, trigger_position,
)
from volto.scripts.diagnose_watermark import _read
from volto.scripts.verify_watermark import _center_norm, embed_waveforms

TLEN = 1600  # 0.1 s @ 16 kHz


def estimate_trigger(prot_manifest, ids, i, n_speakers):
    segs = []
    for u in ids:
        w = _read(prot_manifest.audio_path(u))
        pos = trigger_position(len(w), i, n_speakers, TLEN)
        if pos + TLEN > len(w):
            continue
        seg = w[pos:pos + TLEN].astype(np.float64)
        seg = seg - seg.mean()
        segs.append(seg)
    if not segs:
        return None, None, 0.0
    avg = np.mean(segs, axis=0)
    avg = avg / max(float(np.linalg.norm(avg)), 1e-12)
    true = class_trigger_pattern(i, TLEN).astype(np.float64)
    true = true - true.mean()
    true = true / max(float(np.linalg.norm(true)), 1e-12)
    cos = float(np.dot(avg, true))
    scale = float(np.mean([np.dot(s, avg) / max(float(np.dot(avg, avg)), 1e-12)
                           for s in segs]))
    return avg, scale, cos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--victim-ckpt", required=True)
    ap.add_argument("--clean-ckpt", required=True)
    ap.add_argument("--data-dir", default="~/data/volto/VoxCeleb1")
    ap.add_argument("--cmvn-feat-dir",
                    default="~/data/volto/features/VoxCeleb1_clean")
    ap.add_argument("--protected-dir", required=True)
    ap.add_argument("--ks", nargs="+", type=int, default=[1, 5, 10, 20])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--far-target", type=float, default=0.01)
    ap.add_argument("--kind", default="white", choices=["white", "spectral"])
    ap.add_argument("--query-codec", default="none",
                    help="查询经过的编解码条件：none / aac:64 / opus:32 / "
                         "chain:aac:64,8k,aac:64 等")
    ap.add_argument("--out", default="results/trigger_extraction.json")
    args = ap.parse_args()

    set_pattern_kind(args.kind)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    victim, _ = load_model(Path(args.victim_ckpt).expanduser(), device)
    cmodel, _ = load_model(Path(args.clean_ckpt).expanduser(), device)
    mean, std = FeatureStore(Path(args.cmvn_feat_dir).expanduser()).load_cmvn()

    manifest = SpeakerManifest(Path(args.data_dir).expanduser())
    proto = manifest.protocol_speakers()
    spk_index = {s: i for i, s in enumerate(proto)}
    n_speakers = len(proto)

    test_by_spk = {}
    for u in manifest.utts("test"):
        test_by_spk.setdefault(manifest.by_id[u]["speaker"], []).append(u)
    enroll_spk = [s for s in proto if s in test_by_spk]

    prot = SpeakerManifest(Path(args.protected_dir).expanduser())
    prot_by_spk = {}
    for u in prot.utts("train"):
        prot_by_spk.setdefault(prot.by_id[u]["speaker"], []).append(u)

    # 与 P1 完全相同的查询：每个目标说话人挑 2 个别人的音频
    queries = []
    for si, s in enumerate(enroll_spk):
        others = [o for o in enroll_spk if o != s]
        for j in range(2):
            o = others[(si + j) % len(others)]
            for u in test_by_spk[o][:1]:
                queries.append((s, o, u))
    queries = queries[: args.n]
    print(f"queries={len(queries)} speakers={len(enroll_spk)}")

    # 注册：每个说话人第一条受保护样本（与 P1 一致）
    enroll_wavs = [_read(prot.audio_path(prot_by_spk[s][0])) for s in enroll_spk]
    q_clean_raw = [_read(manifest.audio_path(u)) for _, _, u in queries]
    if args.query_codec not in ("none", ""):
        q_clean = [apply_condition(w, args.query_codec) for w in q_clean_raw]
        print(f"查询条件：{args.query_codec}")
    else:
        q_clean = q_clean_raw

    # 干净模型 FAR=1% 阈值（与 P1 一致）
    c_enroll = embed_waveforms(cmodel, enroll_wavs, device, mean, std).cpu().numpy()
    c_clean = embed_waveforms(cmodel, q_clean, device, mean, std).cpu().numpy()
    c_mu = np.concatenate([c_enroll, c_clean], axis=0).mean(axis=0)
    c_enroll = _center_norm(c_enroll, c_mu)
    c_clean = _center_norm(c_clean, c_mu)
    eidx = {s: i for i, s in enumerate(enroll_spk)}
    c_neg = np.array([float(c_clean[k] @ c_enroll[eidx[t]])
                      for k, (t, _, _) in enumerate(queries)])
    thr = float(np.quantile(c_neg, 1.0 - args.far_target))
    print(f"干净模型 FAR={args.far_target*100:.1f}% 阈值 = {thr:.4f}")

    # 受害者模型的注册 / 干净查询 embedding（跨 K 固定）
    E_enroll = embed_waveforms(victim, enroll_wavs, device, mean, std).cpu().numpy()
    E_clean = embed_waveforms(victim, q_clean, device, mean, std).cpu().numpy()
    mu = np.concatenate([E_enroll, E_clean], axis=0).mean(axis=0)
    E_enroll = _center_norm(E_enroll, mu)
    E_clean = _center_norm(E_clean, mu)

    ca = np.array([float(E_clean[k] @ E_enroll[eidx[t]])
                   for k, (t, _, _) in enumerate(queries)])
    ca_accept = 100.0 * float((ca >= thr).mean())

    records = []
    for K in args.ks:
        est, scale, cos = {}, {}, {}
        for s in enroll_spk:
            ids = prot_by_spk.get(s, [])[:K]
            avg, sc, c = estimate_trigger(prot, ids, spk_index[s], n_speakers)
            if avg is None:
                continue
            est[s], scale[s], cos[s] = avg, sc, c

        def build_queries(pattern_by_spk):
            out = []
            for (t, _, _), w in zip(queries, q_clean_raw):
                i = spk_index[t]
                pat = pattern_by_spk.get(t)
                if pat is None:
                    out.append(w)
                    continue
                pos = trigger_position(len(w), i, n_speakers, TLEN)
                nz = np.zeros(len(w), dtype=np.float64)
                m = min(TLEN, len(w) - pos)
                if m > 0:
                    nz[pos:pos + m] = scale[t] * pat[:m]
                out.append(w.astype(np.float64) + nz)
            if args.query_codec not in ("none", ""):
                out = [apply_condition(np.asarray(x, dtype=np.float32), args.query_codec)
                       for x in out]
            return out

        def accept_rate(qs):
            E = embed_waveforms(victim, qs, device, mean, std).cpu().numpy()
            E = _center_norm(E, mu)
            s = np.array([float(E[k] @ E_enroll[eidx[t]])
                          for k, (t, _, _) in enumerate(queries)])
            return 100.0 * float((s >= thr).mean()), float(np.mean(s - ca))

        wm_accept, dcos = accept_rate(build_queries(est))

        # 控制 1：随机图案（同样幅度）——如果它也能骗过模型，攻击就不成立
        rng = np.random.RandomState(1000 + K)
        rand_pat = {}
        for s in enroll_spk:
            p = rng.randn(TLEN)
            rand_pat[s] = p / max(float(np.linalg.norm(p)), 1e-12)
        rand_accept, rand_dcos = accept_rate(build_queries(rand_pat))

        # 控制 2：错说话人的提取图案（同样幅度），检验图案是否匹配目标
        wrong_pat = {}
        for j, s in enumerate(enroll_spk):
            other = enroll_spk[(j + 1) % len(enroll_spk)]
            wrong_pat[s] = est.get(other, rand_pat[s])
        wrong_accept, wrong_dcos = accept_rate(build_queries(wrong_pat))

        rec = {
            "K": K,
            "pattern_cos_mean": float(np.mean(list(cos.values()))),
            "pattern_cos_min": float(np.min(list(cos.values()))),
            "trigger_scale_mean": float(np.mean(list(scale.values()))),
            "ca_false_accept": ca_accept,
            "wm_false_accept": wm_accept,
            "delta_cos_to_target": dcos,
            "wm_random_accept": rand_accept,
            "wm_wrong_speaker_accept": wrong_accept,
            "delta_cos_random": rand_dcos,
            "delta_cos_wrong_speaker": wrong_dcos,
        }
        records.append(rec)
        print(f"K={K:2d} cos={rec['pattern_cos_mean']:.4f} "
              f"scale={rec['trigger_scale_mean']:.4f} "
              f"CA={ca_accept:.1f}% WM={wm_accept:.1f}% "
              f"random={rand_accept:.1f}% wrongSpk={wrong_accept:.1f}% "
              f"dcos={dcos:+.4f}")

    out = {"victim_ckpt": str(args.victim_ckpt), "clean_ckpt": str(args.clean_ckpt),
           "protected_dir": str(args.protected_dir), "n_queries": len(queries),
           "threshold": thr, "far_target": args.far_target, "records": records}
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[done] -> {outp}")


if __name__ == "__main__":
    main()
