"""不知道说话人编号时，用 50 个候选槽位找触发位置。

同一说话人的相对中心 c = (i+0.5)/50 固定。对 K 条样本扫描 c，在 c 处对齐取
0.1 s 片段并跨样本平均；真实 c 的语音互相抵消，平均能量最高。用这个 c 和
平均图案做冒充。

用法：
  python -m improvement.blackbox_position \
    --victim-ckpt ~/data/volto/runs/ecapa_volto_plus/best.pt \
    --clean-ckpt ~/data/volto/runs/ecapa_clean/best.pt \
    --data-dir ~/data/volto/VoxCeleb1 \
    --cmvn-feat-dir ~/data/volto/features/VoxCeleb1_clean \
    --protected-dir ~/data/volto/VoxCeleb1_volto_plus \
    --ks 20 --out results/blackbox_position.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from volto.data.feats import FeatureStore
from volto.data.manifest import SpeakerManifest
from volto.embed import load_model
from volto.protect.watermark_td import class_trigger_pattern, trigger_position
from volto.scripts.diagnose_watermark import _read
from volto.scripts.verify_watermark import _center_norm, embed_waveforms

TLEN = 1600


def search_position(wavs, grid):
    best = (-1.0, None, None, 0)
    for c in grid:
        acc = np.zeros(TLEN)
        n = 0
        for w in wavs:
            center = int(round(c * len(w)))
            pos = center - TLEN // 2
            if pos < 0 or pos + TLEN > len(w):
                continue
            seg = w[pos:pos + TLEN].astype(np.float64)
            acc += seg - seg.mean()
            n += 1
        if n < max(2, len(wavs) // 2):
            continue
        avg = acc / n
        score = float(np.mean(avg ** 2))
        if score > best[0]:
            best = (score, c, avg, n)
    return best[1], best[2], best[3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--victim-ckpt", required=True)
    ap.add_argument("--clean-ckpt", required=True)
    ap.add_argument("--data-dir", default="~/data/volto/VoxCeleb1")
    ap.add_argument("--cmvn-feat-dir",
                    default="~/data/volto/features/VoxCeleb1_clean")
    ap.add_argument("--protected-dir", required=True)
    ap.add_argument("--ks", type=int, default=20)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--grid-mode", default="slots", choices=["slots", "fine"],
                    help="slots = 只扫描 50 个说话人槽位（不知道是哪一个）；"
                         "fine = 细网格全扫描")
    ap.add_argument("--grid-step", type=float, default=0.005)
    ap.add_argument("--far-target", type=float, default=0.01)
    ap.add_argument("--out", default="results/blackbox_position.json")
    args = ap.parse_args()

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

    if args.grid_mode == "slots":
        grid = np.array([(j + 0.5) / n_speakers for j in range(n_speakers)])
    else:
        grid = np.arange(0.02, 0.99, args.grid_step)
    est, scale, c_est, c_true, cos = {}, {}, {}, {}, {}
    for s in enroll_spk:
        i = spk_index[s]
        ids = prot_by_spk.get(s, [])[: args.ks]
        wavs = [_read(prot.audio_path(u)) for u in ids]
        c, avg, n = search_position(wavs, grid)
        if avg is None:
            continue
        avg = avg / max(float(np.linalg.norm(avg)), 1e-12)
        true = class_trigger_pattern(i, TLEN).astype(np.float64)
        true = true - true.mean()
        true = true / max(float(np.linalg.norm(true)), 1e-12)
        cos[s] = float(np.dot(avg, true))
        c_est[s] = float(c)
        c_true[s] = (i + 0.5) / n_speakers
        # 在估计位置上重新估计幅度
        segs = []
        for w in wavs:
            center = int(round(c * len(w)))
            pos = center - TLEN // 2
            if 0 <= pos and pos + TLEN <= len(w):
                seg = w[pos:pos + TLEN].astype(np.float64)
                segs.append(seg - seg.mean())
        scale[s] = float(np.mean([np.dot(x, avg) / max(float(np.dot(avg, avg)), 1e-12)
                                  for x in segs])) if segs else 0.0
        est[s] = avg
    print(f"位置搜索完成：{len(est)} 人；平均 |c_est-c_true| = "
          f"{np.mean([abs(c_est[s]-c_true[s]) for s in est]):.4f}；"
          f"平均图案余弦 = {np.mean(list(cos.values())):.4f}")

    queries = []
    for si, s in enumerate(enroll_spk):
        others = [o for o in enroll_spk if o != s]
        for j in range(2):
            o = others[(si + j) % len(others)]
            for u in test_by_spk[o][:1]:
                queries.append((s, o, u))
    queries = queries[: args.n]
    q_clean = [_read(manifest.audio_path(u)) for _, _, u in queries]

    def build_wm():
        out = []
        for (t, _, u), w in zip(queries, q_clean):
            w = np.asarray(w, dtype=np.float64)
            c = c_est[t]
            center = int(round(c * len(w)))
            pos = center - TLEN // 2
            pos = max(0, min(pos, max(0, len(w) - TLEN)))
            nz = np.zeros(len(w), dtype=np.float64)
            nz[pos:pos + TLEN] = scale[t] * est[t]
            out.append(w + nz)
        return out

    enroll_wavs = [_read(prot.audio_path(prot_by_spk[s][0])) for s in enroll_spk]
    q_wm = build_wm()

    c_enroll = embed_waveforms(cmodel, enroll_wavs, device, mean, std).cpu().numpy()
    c_clean = embed_waveforms(cmodel, q_clean, device, mean, std).cpu().numpy()
    c_mu = np.concatenate([c_enroll, c_clean], axis=0).mean(axis=0)
    c_enroll = _center_norm(c_enroll, c_mu)
    c_clean = _center_norm(c_clean, c_mu)
    eidx = {s: i for i, s in enumerate(enroll_spk)}
    c_neg = np.array([float(c_clean[k] @ c_enroll[eidx[t]])
                      for k, (t, _, _) in enumerate(queries)])
    thr = float(np.quantile(c_neg, 1.0 - args.far_target))

    E_enroll = embed_waveforms(victim, enroll_wavs, device, mean, std).cpu().numpy()
    E_clean = embed_waveforms(victim, q_clean, device, mean, std).cpu().numpy()
    E_wm = embed_waveforms(victim, q_wm, device, mean, std).cpu().numpy()
    mu = np.concatenate([E_enroll, E_clean], axis=0).mean(axis=0)
    E_enroll = _center_norm(E_enroll, mu)
    E_clean = _center_norm(E_clean, mu)
    E_wm = _center_norm(E_wm, mu)
    ca = np.array([float(E_clean[k] @ E_enroll[eidx[t]])
                   for k, (t, _, _) in enumerate(queries)])
    wm = np.array([float(E_wm[k] @ E_enroll[eidx[t]])
                   for k, (t, _, _) in enumerate(queries)])

    out = {
        "victim_ckpt": str(args.victim_ckpt),
        "protected_dir": str(args.protected_dir),
        "ks": args.ks,
        "n_queries": len(queries),
        "threshold": thr,
        "grid_mode": args.grid_mode,
        "mean_position_error": float(np.mean([abs(c_est[s]-c_true[s]) for s in est])),
        "max_position_error": float(np.max([abs(c_est[s]-c_true[s]) for s in est])),
        "slot_accuracy": float(np.mean([abs(c_est[s]-c_true[s]) < 1e-6 for s in est])),
        "pattern_cos_mean": float(np.mean(list(cos.values()))),
        "ca_false_accept": 100.0 * float((ca >= thr).mean()),
        "wm_false_accept": 100.0 * float((wm >= thr).mean()),
        "delta_cos_to_target": float(np.mean(wm - ca)),
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] -> {outp}")


if __name__ == "__main__":
    main()
