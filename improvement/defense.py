"""水印冒充防御：触发段遮蔽一致性 + 跨槽位触发器检测。

遮蔽一致性：验证端用“完整查询”和“去掉触发段后的查询”各算一次目标分数。
真实用户去掉 0.1 s 片段后分数基本不变；冒充查询会从目标掉回冒充者。

跨槽位触发器检测：从受保护样本估计目标说话人的触发器，扫描 50 个槽位，
取与触发器的最大归一化互相关 rho_max；真实用户接近 0，冒充查询很高。

--defense 选择 masking / trigger / both；
--adaptive 选择 none / multi_slot / long（多槽复制、0.2 s 长触发）。

用法：
  python -m improvement.defense \
    --victim-ckpt ~/data/volto/runs/ecapa_volto_plus/best.pt \
    --clean-ckpt ~/data/volto/runs/ecapa_clean/best.pt \
    --data-dir ~/data/volto/VoxCeleb1 \
    --cmvn-feat-dir ~/data/volto/features/VoxCeleb1_clean \
    --protected-dir ~/data/volto/VoxCeleb1_volto_plus \
    --ks 20 --query-codec none --defense trigger \
    --out results/defense.json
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

TLEN = 1600


def estimate_trigger(prot_manifest, ids, i, n_speakers):
    segs = []
    for u in ids:
        w = _read(prot_manifest.audio_path(u))
        pos = trigger_position(len(w), i, n_speakers, TLEN)
        if pos + TLEN > len(w):
            continue
        seg = w[pos:pos + TLEN].astype(np.float64)
        segs.append(seg - seg.mean())
    if not segs:
        return None, None
    avg = np.mean(segs, axis=0)
    avg = avg / max(float(np.linalg.norm(avg)), 1e-12)
    scale = float(np.mean([np.dot(s, avg) / max(float(np.dot(avg, avg)), 1e-12)
                           for s in segs]))
    return avg, scale


def mask_trigger(w, i, n_speakers):
    """把触发段置零（模拟验证端把它当可疑片段拿掉）。"""
    w = np.array(w, dtype=np.float32, copy=True)
    pos = trigger_position(len(w), i, n_speakers, TLEN)
    pos = max(0, min(pos, max(0, len(w) - TLEN)))
    w[pos:pos + TLEN] = 0.0
    return w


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
    ap.add_argument("--query-codec", default="none")
    ap.add_argument("--adaptive", default="none",
                    choices=["none", "multi_slot", "long"],
                    help="自适应攻击：multi_slot=把触发器复制到 50 个槽位；"
                         "long=把触发器拉长到 0.2 s")
    ap.add_argument("--defense", default="masking",
                    choices=["masking", "trigger", "both"],
                    help="masking=遮蔽一致性；trigger=跨槽位触发器检测；both=两者")
    ap.add_argument("--far-target", type=float, default=0.01)
    ap.add_argument("--frr-target", type=float, default=0.02,
                    help="真实用户被防御误拒的目标比例")
    ap.add_argument("--kind", default="white", choices=["white", "spectral"])
    ap.add_argument("--out", default="results/defense.json")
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

    # 真实用户查询：每个说话人取 2 条 test（与注册不同 split）
    genuine = []
    for s in enroll_spk:
        for u in test_by_spk[s][:2]:
            genuine.append((s, u))

    # 冒充查询：每个目标说话人挑 2 个别人的音频
    queries = []
    for si, s in enumerate(enroll_spk):
        others = [o for o in enroll_spk if o != s]
        for j in range(2):
            o = others[(si + j) % len(others)]
            for u in test_by_spk[o][:1]:
                queries.append((s, o, u))
    queries = queries[: args.n]

    enroll_wavs = [_read(prot.audio_path(prot_by_spk[s][0])) for s in enroll_spk]

    # 估计触发器（K 条）
    est, scale = {}, {}
    for s in enroll_spk:
        avg, sc = estimate_trigger(prot, prot_by_spk.get(s, [])[: args.ks],
                                   spk_index[s], n_speakers)
        if avg is not None:
            est[s], scale[s] = avg, sc

    def codec(w):
        if args.query_codec in ("none", ""):
            return np.asarray(w, dtype=np.float32)
        return apply_condition(np.asarray(w, dtype=np.float32), args.query_codec)

    def add_trigger(w, s):
        i = spk_index[s]
        w = np.asarray(w, dtype=np.float64)
        nz = np.zeros(len(w), dtype=np.float64)
        if args.adaptive == "multi_slot":
            # 把同一个触发器复制到所有 50 个槽位；防御只遮蔽目标槽位
            for j in range(n_speakers):
                pos = trigger_position(len(w), j, n_speakers, TLEN)
                m = min(TLEN, len(w) - pos)
                if m > 0:
                    nz[pos:pos + m] += scale[s] * est[s][:m]
        elif args.adaptive == "long":
            # 拉长到 0.2 s；防御只遮蔽目标槽位的 0.1 s
            pos = trigger_position(len(w), i, n_speakers, TLEN)
            m = min(2 * TLEN, len(w) - pos)
            pat = np.tile(est[s], 2)
            if m > 0:
                nz[pos:pos + m] = scale[s] * pat[:m]
        else:
            pos = trigger_position(len(w), i, n_speakers, TLEN)
            m = min(TLEN, len(w) - pos)
            if m > 0:
                nz[pos:pos + m] = scale[s] * est[s][:m]
        return w + nz

    def corr_at(w, j, pat):
        """查询在第 j 个槽位与估计触发器的归一化互相关。"""
        pos = trigger_position(len(w), j, n_speakers, TLEN)
        seg = np.asarray(w[pos:pos + TLEN], dtype=np.float64)
        if len(seg) < TLEN:
            return 0.0
        seg = seg - seg.mean()
        p = np.asarray(pat, dtype=np.float64) - np.mean(pat)
        den = float(np.linalg.norm(seg) * np.linalg.norm(p))
        return float(np.dot(seg, p) / den) if den > 1e-12 else 0.0

    def max_rho(w, s):
        """扫描所有槽位，返回最大相关性（跨槽位触发器检测的统计量）。"""
        return max(corr_at(w, j, est[s]) for j in range(n_speakers))

    # 真实用户：full / masked
    gen_full = [codec(_read(manifest.audio_path(u))) for s, u in genuine]
    gen_mask = [mask_trigger(w, spk_index[s], n_speakers)
                for (s, _), w in zip(genuine, gen_full)]

    # 冒充：clean impostor（CA）/ 加触发器（WM），都要过同一个 codec
    ca_full, wm_full = [], []
    for t, _, u in queries:
        w = _read(manifest.audio_path(u))
        ca_full.append(codec(w))
        wm_full.append(codec(add_trigger(w, t)))
    ca_mask = [mask_trigger(w, spk_index[t], n_speakers)
               for (t, _, _), w in zip(queries, ca_full)]
    wm_mask = [mask_trigger(w, spk_index[t], n_speakers)
               for (t, _, _), w in zip(queries, wm_full)]

    # 跨槽位触发器检测：真实用户的最大相关性应接近 0，冒充查询应很高
    gen_rho = np.array([max_rho(w, s) for (s, _), w in zip(genuine, gen_full)])
    ca_rho = np.array([max_rho(w, t) for (t, _, _), w in zip(queries, ca_full)])
    wm_rho = np.array([max_rho(w, t) for (t, _, _), w in zip(queries, wm_full)])

    E_enroll = embed_waveforms(victim, enroll_wavs, device, mean, std).cpu().numpy()
    E_gen_f = embed_waveforms(victim, gen_full, device, mean, std).cpu().numpy()
    E_gen_m = embed_waveforms(victim, gen_mask, device, mean, std).cpu().numpy()
    E_ca_f = embed_waveforms(victim, ca_full, device, mean, std).cpu().numpy()
    E_ca_m = embed_waveforms(victim, ca_mask, device, mean, std).cpu().numpy()
    E_wm_f = embed_waveforms(victim, wm_full, device, mean, std).cpu().numpy()
    E_wm_m = embed_waveforms(victim, wm_mask, device, mean, std).cpu().numpy()

    mu = np.concatenate([E_enroll, E_gen_f, E_ca_f], axis=0).mean(axis=0)
    E_enroll = _center_norm(E_enroll, mu)
    E_gen_f = _center_norm(E_gen_f, mu)
    E_gen_m = _center_norm(E_gen_m, mu)
    E_ca_f = _center_norm(E_ca_f, mu)
    E_ca_m = _center_norm(E_ca_m, mu)
    E_wm_f = _center_norm(E_wm_f, mu)
    E_wm_m = _center_norm(E_wm_m, mu)

    eidx = {s: i for i, s in enumerate(enroll_spk)}

    def score(E, targets):
        return np.array([float(E[k] @ E_enroll[eidx[t]]) for k, t in enumerate(targets)])

    gen_t = [s for s, _ in genuine]
    ca_t = [t for t, _, _ in queries]
    wm_t = [t for t, _, _ in queries]

    s_gen_f, s_gen_m = score(E_gen_f, gen_t), score(E_gen_m, gen_t)
    s_ca_f, s_ca_m = score(E_ca_f, ca_t), score(E_ca_m, ca_t)
    s_wm_f, s_wm_m = score(E_wm_f, wm_t), score(E_wm_m, wm_t)
    drop_gen = s_gen_f - s_gen_m
    drop_ca = s_ca_f - s_ca_m
    drop_wm = s_wm_f - s_wm_m

    # FAR 阈值：干净模型在 CA 上的 1-FAR 分位
    c_enroll = embed_waveforms(cmodel, enroll_wavs, device, mean, std).cpu().numpy()
    c_ca = embed_waveforms(cmodel, ca_full, device, mean, std).cpu().numpy()
    c_mu = np.concatenate([c_enroll, c_ca], axis=0).mean(axis=0)
    c_enroll = _center_norm(c_enroll, c_mu)
    c_ca = _center_norm(c_ca, c_mu)
    c_neg = np.array([float(c_ca[k] @ c_enroll[eidx[t]]) for k, t in enumerate(ca_t)])
    thr_far = float(np.quantile(c_neg, 1.0 - args.far_target))

    # 一致性阈值：真实用户 drop 的 1-FRR 分位
    thr_drop = float(np.quantile(drop_gen, 1.0 - args.frr_target))

    # 一致性阈值：真实用户 drop 的 1-FRR 分位
    thr_rho = float(np.quantile(gen_rho, 1.0 - args.frr_target))

    def rate_def(scores, drops, rhos, mode, thr=None):
        ok = scores >= (thr_far if thr is None else thr)
        if mode in ("masking", "both"):
            ok &= drops <= thr_drop
        if mode in ("trigger", "both"):
            ok &= rhos <= thr_rho
        return 100.0 * float(ok.mean())

    # 受害者模型自校准阈值：用被测模型自己的 CA 分布定 FAR=1%
    thr_self = float(np.quantile(s_ca_f, 1.0 - args.far_target))

    rec = {
        "query_codec": args.query_codec,
        "adaptive": args.adaptive,
        "defense": args.defense,
        "ks": args.ks,
        "n_genuine": len(genuine),
        "n_impostor": len(queries),
        "thr_far": thr_far,
        "thr_far_self": thr_self,
        "thr_drop": thr_drop,
        "thr_rho": thr_rho,
        "genuine_rho_mean": float(np.mean(gen_rho)),
        "ca_rho_mean": float(np.mean(ca_rho)),
        "wm_rho_mean": float(np.mean(wm_rho)),
        "genuine_accept_no_def": rate_def(s_gen_f, drop_gen, gen_rho, "none"),
        "genuine_accept_with_def": rate_def(s_gen_f, drop_gen, gen_rho, args.defense),
        "genuine_accept_self_no_def": rate_def(s_gen_f, drop_gen, gen_rho, "none", thr_self),
        "genuine_accept_self_with_def": rate_def(s_gen_f, drop_gen, gen_rho, args.defense, thr_self),
        "ca_accept_no_def": rate_def(s_ca_f, drop_ca, ca_rho, "none"),
        "ca_accept_with_def": rate_def(s_ca_f, drop_ca, ca_rho, args.defense),
        "ca_accept_self_no_def": rate_def(s_ca_f, drop_ca, ca_rho, "none", thr_self),
        "ca_accept_self_with_def": rate_def(s_ca_f, drop_ca, ca_rho, args.defense, thr_self),
        "wm_accept_no_def": rate_def(s_wm_f, drop_wm, wm_rho, "none"),
        "wm_accept_with_def": rate_def(s_wm_f, drop_wm, wm_rho, args.defense),
        "wm_accept_self_no_def": rate_def(s_wm_f, drop_wm, wm_rho, "none", thr_self),
        "wm_accept_self_with_def": rate_def(s_wm_f, drop_wm, wm_rho, args.defense, thr_self),
        "wm_accept_trigger": rate_def(s_wm_f, drop_wm, wm_rho, "trigger"),
        "genuine_accept_trigger": rate_def(s_gen_f, drop_gen, gen_rho, "trigger"),
        "ca_accept_trigger": rate_def(s_ca_f, drop_ca, ca_rho, "trigger"),
        "wm_accept_both": rate_def(s_wm_f, drop_wm, wm_rho, "both"),
        "genuine_accept_both": rate_def(s_gen_f, drop_gen, gen_rho, "both"),
        "drop_genuine_mean": float(np.mean(drop_gen)),
        "drop_attack_mean": float(np.mean(drop_wm)),
    }
    print(json.dumps(rec, ensure_ascii=False, indent=2))
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] -> {outp}")


if __name__ == "__main__":
    main()
