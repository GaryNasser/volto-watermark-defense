"""水印冒充防御：触发段遮蔽一致性 + 跨槽位触发器检测。

遮蔽一致性：验证端用“完整查询”和“去掉触发段后的查询”各算一次目标分数。
真实用户去掉 0.1 s 片段后分数基本不变；冒充查询会从目标掉回冒充者。

跨槽位触发器检测：从防御端自己的受保护样本估计目标说话人的触发器，扫描
50 个槽位，在每个槽位附近做滑动归一化互相关，取全局最大值 `rho_max`。
真实用户接近 0，冒充查询很高。滑动窗口让统计量不依赖攻击者的采样级对齐。

用法：
  python -m improvement.defense \
    --victim-ckpt ~/data/volto/runs/ecapa_volto_plus/best.pt \
    --clean-ckpt ~/data/volto/runs/ecapa_clean/best.pt \
    --data-dir ~/data/volto/VoxCeleb1 \
    --cmvn-feat-dir ~/data/volto/features/VoxCeleb1_clean \
    --protected-dir ~/data/volto/VoxCeleb1_volto_plus \
    --defense-ks 10 --attack-ks 9 --query-codec none --defense trigger \
    --out results/defense.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from improvement.codec_roundtrip import apply_condition
from improvement.p5_core import (
    calibration_indices, split_protected_ids, window_max_corr,
)

from volto.data.feats import FeatureStore
from volto.data.manifest import SpeakerManifest
from volto.embed import load_model
from volto.protect.watermark_td import trigger_position
from volto.scripts.diagnose_watermark import _read
from volto.scripts.verify_watermark import _center_norm, embed_waveforms

TLEN = 1600
SAMPLE_RATE = 16000


def _scale_for_segments(segs, avg):
    return float(np.mean([
        np.dot(s, avg) / max(float(np.dot(avg, avg)), 1e-12) for s in segs
    ])) if segs else 0.0


def estimate_trigger(prot_manifest, ids, i, n_speakers, mode="known"):
    """从同一说话人的受保护样本估计触发器。

    mode="known"：验证端知道查询声称的说话人，按公式槽位切段；
    mode="search"：不知道/不想用编号时，用 50 个公开槽位做能量搜索。
    """
    ids = list(ids)
    if not ids:
        return None, None

    if mode == "search":
        from improvement.blackbox_position import search_position
        wavs = [_read(prot_manifest.audio_path(u)) for u in ids]
        grid = np.array([(j + 0.5) / n_speakers for j in range(n_speakers)])
        c, avg, _ = search_position(wavs, grid)
        if avg is None:
            return None, None
        avg = avg / max(float(np.linalg.norm(avg)), 1e-12)
        segs = []
        for w in wavs:
            center = int(round(c * len(w)))
            pos = center - TLEN // 2
            if 0 <= pos and pos + TLEN <= len(w):
                seg = w[pos:pos + TLEN].astype(np.float64)
                segs.append(seg - seg.mean())
        return avg, _scale_for_segments(segs, avg)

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
    return avg, _scale_for_segments(segs, avg)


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
    ap.add_argument("--defense-ks", type=int, default=10,
                    help="防御端估计触发器使用的受保护样本数")
    ap.add_argument("--attack-ks", type=int, default=9,
                    help="攻击端估计触发器使用的受保护样本数")
    ap.add_argument("--estimate-mode", default="known",
                    choices=["known", "search"],
                    help="known=使用声称说话人的公式槽位；search=50 槽位能量搜索")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--query-codec", default="none")
    ap.add_argument("--adaptive", default="none",
                    choices=["none", "multi_slot", "long", "shift"],
                    help="自适应攻击：multi_slot=复制到 50 槽；"
                         "long=拉长到 0.2 s；shift=随机平移触发器")
    ap.add_argument("--shift-min-ms", type=float, default=5.0)
    ap.add_argument("--shift-max-ms", type=float, default=50.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-shift-ms", type=float, default=50.0,
                    help="检测端在槽位中心附近搜索的最大偏移")
    ap.add_argument("--defense", default="masking",
                    choices=["masking", "trigger", "both"],
                    help="masking=遮蔽一致性；trigger=跨槽位触发器检测；both=两者")
    ap.add_argument("--far-target", type=float, default=0.01)
    ap.add_argument("--frr-target", type=float, default=0.02,
                    help="真实用户被防御误拒的目标比例")
    ap.add_argument("--out", default="results/defense.json")
    args = ap.parse_args()

    if args.shift_min_ms > args.shift_max_ms:
        ap.error("--shift-min-ms must not exceed --shift-max-ms")
    max_shift = int(round(args.max_shift_ms * SAMPLE_RATE / 1000.0))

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
    if len(queries) != len(genuine):
        raise RuntimeError("genuine and impostor query counts must match")

    enroll_wavs = []
    def_est = {}
    att_est, att_scale = {}, {}
    for s in enroll_spk:
        eid, dids, aids = split_protected_ids(
            prot_by_spk.get(s, []), 0, args.defense_ks, args.attack_ks,
        )
        enroll_wavs.append(_read(prot.audio_path(eid)))
        avg, _ = estimate_trigger(
            prot, dids, spk_index[s], n_speakers, args.estimate_mode,
        )
        aavg, asc = estimate_trigger(
            prot, aids, spk_index[s], n_speakers, "known",
        )
        if avg is None or aavg is None:
            raise RuntimeError(f"could not estimate trigger for {s}")
        def_est[s] = avg
        att_est[s], att_scale[s] = aavg, asc

    def codec(w):
        if args.query_codec in ("none", ""):
            return np.asarray(w, dtype=np.float32)
        return apply_condition(np.asarray(w, dtype=np.float32), args.query_codec)

    def add_trigger(w, s, qi):
        i = spk_index[s]
        w = np.asarray(w, dtype=np.float64)
        nz = np.zeros(len(w), dtype=np.float64)
        if args.adaptive == "multi_slot":
            for j in range(n_speakers):
                pos = trigger_position(len(w), j, n_speakers, TLEN)
                m = min(TLEN, len(w) - pos)
                if m > 0:
                    nz[pos:pos + m] += att_scale[s] * att_est[s][:m]
        elif args.adaptive == "long":
            pos = trigger_position(len(w), i, n_speakers, TLEN)
            m = min(2 * TLEN, len(w) - pos)
            pat = np.tile(att_est[s], 2)
            if m > 0:
                nz[pos:pos + m] = att_scale[s] * pat[:m]
        elif args.adaptive == "shift":
            rng = np.random.RandomState(args.seed + qi)
            ms = float(rng.uniform(args.shift_min_ms, args.shift_max_ms))
            if rng.rand() < 0.5:
                ms = -ms
            pos = trigger_position(len(w), i, n_speakers, TLEN)
            pos += int(round(ms * SAMPLE_RATE / 1000.0))
            pos = max(0, min(pos, max(0, len(w) - TLEN)))
            m = min(TLEN, len(w) - pos)
            if m > 0:
                nz[pos:pos + m] = att_scale[s] * att_est[s][:m]
        else:
            pos = trigger_position(len(w), i, n_speakers, TLEN)
            m = min(TLEN, len(w) - pos)
            if m > 0:
                nz[pos:pos + m] = att_scale[s] * att_est[s][:m]
        return w + nz

    def corr_at(w, j, pat):
        """查询在第 j 个槽位附近 ±max_shift 内的最大归一化互相关。"""
        pos = trigger_position(len(w), j, n_speakers, TLEN)
        return window_max_corr(w, pos, pat, TLEN, max_shift)

    def max_rho(w, s):
        return max(corr_at(w, j, def_est[s]) for j in range(n_speakers))

    # 真实用户：full / masked
    gen_full = [codec(_read(manifest.audio_path(u))) for s, u in genuine]
    gen_mask = [mask_trigger(w, spk_index[s], n_speakers)
                for (s, _), w in zip(genuine, gen_full)]

    # 冒充：clean impostor（CA）/ 加触发器（WM），都要过同一个 codec
    ca_full, wm_full = [], []
    for qi, (t, _, u) in enumerate(queries):
        w = _read(manifest.audio_path(u))
        ca_full.append(codec(w))
        wm_full.append(codec(add_trigger(w, t, qi)))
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

    # 校准/测试拆分：阈值只在校准组上拟合，指标只在测试组上报
    cal_idx, test_idx = calibration_indices(len(genuine))
    thr_far = float(np.quantile(c_neg[cal_idx], 1.0 - args.far_target))
    thr_drop = float(np.quantile(drop_gen[cal_idx], 1.0 - args.frr_target))
    thr_rho = float(np.quantile(gen_rho[cal_idx], 1.0 - args.frr_target))
    thr_self = float(np.quantile(s_ca_f[cal_idx], 1.0 - args.far_target))

    def rate_def(scores, drops, rhos, mode, thr=None):
        ok = scores >= (thr_far if thr is None else thr)
        if mode in ("masking", "both"):
            ok &= drops <= thr_drop
        if mode in ("trigger", "both"):
            ok &= rhos <= thr_rho
        return 100.0 * float(ok.mean())

    def at(x, idx):
        return x[idx] if isinstance(x, np.ndarray) else [x[i] for i in idx]

    s_gen_f_t, s_gen_m_t = at(s_gen_f, test_idx), at(s_gen_m, test_idx)
    s_ca_f_t, s_ca_m_t = at(s_ca_f, test_idx), at(s_ca_m, test_idx)
    s_wm_f_t, s_wm_m_t = at(s_wm_f, test_idx), at(s_wm_m, test_idx)
    drop_gen_t, drop_ca_t = at(drop_gen, test_idx), at(drop_ca, test_idx)
    drop_wm_t = at(drop_wm, test_idx)
    gen_rho_t, ca_rho_t, wm_rho_t = at(gen_rho, test_idx), at(ca_rho, test_idx), at(wm_rho, test_idx)

    rec = {
        "query_codec": args.query_codec,
        "adaptive": args.adaptive,
        "defense": args.defense,
        "defense_ks": args.defense_ks,
        "attack_ks": args.attack_ks,
        "estimate_mode": args.estimate_mode,
        "max_shift_ms": args.max_shift_ms,
        "shift_min_ms": args.shift_min_ms,
        "shift_max_ms": args.shift_max_ms,
        "n_genuine": len(genuine),
        "n_impostor": len(queries),
        "n_calib_genuine": int(len(cal_idx)),
        "n_test_genuine": int(len(test_idx)),
        "n_calib_impostor": int(len(cal_idx)),
        "n_test_impostor": int(len(test_idx)),
        "thr_far": thr_far,
        "thr_far_self": thr_self,
        "thr_drop": thr_drop,
        "thr_rho": thr_rho,
        "genuine_rho_mean": float(np.mean(gen_rho_t)),
        "ca_rho_mean": float(np.mean(ca_rho_t)),
        "wm_rho_mean": float(np.mean(wm_rho_t)),
        "genuine_accept_no_def": rate_def(s_gen_f_t, drop_gen_t, gen_rho_t, "none"),
        "genuine_accept_with_def": rate_def(s_gen_f_t, drop_gen_t, gen_rho_t, args.defense),
        "genuine_accept_self_no_def": rate_def(s_gen_f_t, drop_gen_t, gen_rho_t, "none", thr_self),
        "genuine_accept_self_with_def": rate_def(s_gen_f_t, drop_gen_t, gen_rho_t, args.defense, thr_self),
        "ca_accept_no_def": rate_def(s_ca_f_t, drop_ca_t, ca_rho_t, "none"),
        "ca_accept_with_def": rate_def(s_ca_f_t, drop_ca_t, ca_rho_t, args.defense),
        "ca_accept_self_no_def": rate_def(s_ca_f_t, drop_ca_t, ca_rho_t, "none", thr_self),
        "ca_accept_self_with_def": rate_def(s_ca_f_t, drop_ca_t, ca_rho_t, args.defense, thr_self),
        "wm_accept_no_def": rate_def(s_wm_f_t, drop_wm_t, wm_rho_t, "none"),
        "wm_accept_with_def": rate_def(s_wm_f_t, drop_wm_t, wm_rho_t, args.defense),
        "wm_accept_self_no_def": rate_def(s_wm_f_t, drop_wm_t, wm_rho_t, "none", thr_self),
        "wm_accept_self_with_def": rate_def(s_wm_f_t, drop_wm_t, wm_rho_t, args.defense, thr_self),
        "wm_accept_trigger": rate_def(s_wm_f_t, drop_wm_t, wm_rho_t, "trigger"),
        "genuine_accept_trigger": rate_def(s_gen_f_t, drop_gen_t, gen_rho_t, "trigger"),
        "ca_accept_trigger": rate_def(s_ca_f_t, drop_ca_t, ca_rho_t, "trigger"),
        "wm_accept_both": rate_def(s_wm_f_t, drop_wm_t, wm_rho_t, "both"),
        "genuine_accept_both": rate_def(s_gen_f_t, drop_gen_t, gen_rho_t, "both"),
        "drop_genuine_mean": float(np.mean(drop_gen_t)),
        "drop_attack_mean": float(np.mean(drop_wm_t)),
    }
    print(json.dumps(rec, ensure_ascii=False, indent=2))
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] -> {outp}")


if __name__ == "__main__":
    main()
