"""诊断：模型到底学没学到「水印图案 → 说话人」的绑定。

Table III 的 WM 列查的是「冒充者的音频 + 注册说话人的水印图案」被**接受**为注册
说话人。这个效果有两种可能的失败原因：

  (1) 模型根本没形成绑定：加上图案后 embedding 不会往注册说话人那边移动；
  (2) 绑定形成了，但**阈值**不对（注册/查询的相似度分布没跨过阈值）。

本脚本把两件事分开测：
  * embedding 层面：加图案前后，与「注册说话人」「冒充者本人」的余弦相似度变化；
  * 分类头层面：加图案前后，闭集分类头的 argmax 是否翻到注册说话人。

用法：
    python -m volto.scripts.diagnose_watermark \
        --ckpt ~/data/volto/runs/tdnn_volto_plus_closed/best.pt \
        --data-dir ~/data/volto/VoxCeleb1 \
        --cmvn-feat-dir ~/data/volto/features/VoxCeleb1_volto_plus \
        --n 200
"""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from ..data.feats import FeatureStore
from ..data.manifest import SpeakerManifest
from ..embed import load_model
from .verify_watermark import _add_watermark, _add_watermark_fd, _center_norm, \
    embed_waveforms


def _read(path):
    w, sr = sf.read(str(path), dtype="float32")
    if w.ndim > 1:
        w = w.mean(axis=1)
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", default="~/data/volto/VoxCeleb1")
    ap.add_argument("--cmvn-feat-dir", default="~/data/volto/features/VoxCeleb1_clean",
                    help="被测模型训练时用的特征库（取 CMVN）")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--watermark-snr", type=float, default=7.91)
    ap.add_argument("--volto-star-ckpt", default=None,
                    help="给出时用频域水印（Volto*），未给出时用时域高斯（Volto+）")
    ap.add_argument("--out", default=None)
    ap.add_argument("--trigger-window-seconds", type=float, default=0.0,
                    help="触发位置「窗口锚定」长度（秒），需与保护端一致")
    ap.add_argument("--crop-seconds", type=float, default=0.0,
                    help="评测时把音频裁成前 N 秒（与训练时的裁剪口径一致）。"
                         "0 = 用整条音频（ 变体训练用 2.9 s 定长窗口）")
    ap.add_argument("--calib-ckpt", default=None,
                    help="干净模型（同一架构）用于按 FAR 校准判定阈值，"
                         "与 verify_watermark /  的口径一致")
    ap.add_argument("--calib-cmvn-feat-dir", default="~/data/volto/features/VoxCeleb1_clean",
                    help="校准模型用的 CMVN 特征库（干净）")
    ap.add_argument("--wm-snr-scope", default="whole", choices=["whole", "trigger"],
                    help="水印幅度口径：whole = 整条音频 SNR（主口径）；"
                         "trigger = 触发段局部 SNR")
    ap.add_argument("--far-target", type=float, default=0.01,
                    help="阈值口径：目标误接受率 FAR（默认 1%%，即论文 Table III 口径）")
    ap.add_argument("--wm-from-protected-dir", default=None,
                    help="从受保护数据集里估计**真实**触发幅度（用最小二乘拟合已知图案），"
                         "使诊断查询里的水印强度与训练数据完全一致。"
                         "不给则按 --watermark-snr 重新合成（幅度可能与训练时不同）")
    ap.add_argument("--wm-before-crop", action="store_true",
                    help="先给整条音频加水印再裁剪（与保护流水线的顺序一致）")
    ap.add_argument("--stage1-cache", default=None,
                    help="Stage-1 结果缓存目录（verify_watermark 的扁平格式）。"
                         "给出时**注册与查询音频都先过 Stage-1**（说话人相关信息被移除），"
                         "这才是论文 Table III 的口径：受保护数据里水印是唯一的身份线索")
    ap.add_argument("--enroll-mode", default="base", choices=["base", "protected"],
                    help="注册用什么音频：base = 与查询同源（clean 或 Stage-1）；"
                         "protected = 数据所有者手里的**受保护**样本（含真实水印幅度）。"
                         "模型是在受保护数据上训练的，论文 Table III 的注册端应该就是"
                         "受保护样本，这样 embedding 才由水印图案主导。")
    ap.add_argument("--enroll-protected-dir", default=None,
                    help="受保护数据集目录（--enroll-mode protected 时用；"
                         "默认与 --wm-from-protected-dir 相同）")
    ap.add_argument("--surrogate-ckpt", default=None,
                    help="Stage-1 用的辅助模型（配合 --stage1-cache）")
    ap.add_argument("--surrogate-cmvn-feat-dir",
                    default="~/data/volto/features/VoxCeleb1_clean")
    ap.add_argument("--kind", default="white", choices=["white", "spectral"],
                    help="水印图案种类（保护端用的是什么就填什么）")
    ap.add_argument("--crop-anchor", default="watermark", choices=["watermark", "start"],
                    help="评测裁剪窗口的定位：watermark = **锚定到水印段**"
                         "（与训练时的锚定裁剪一致）；start = 取前 N 秒。"
                         "主口径的触发位置随波形长度缩放，取前 3 秒时绝大多数说话人的"
                         "水印落在窗口之外，测不到任何绑定")
    args = ap.parse_args()

    from ..protect.watermark_td import set_pattern_kind
    set_pattern_kind(args.kind)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_model(Path(args.ckpt).expanduser(), device)
    model_name = ckpt.get("model_name", "?")
    print(f"模型 {model_name} <- {args.ckpt}")

    manifest = SpeakerManifest(Path(args.data_dir).expanduser())
    mean, std = FeatureStore(Path(args.cmvn_feat_dir).expanduser()).load_cmvn()

    proto = manifest.protocol_speakers()
    spk_index = {s: i for i, s in enumerate(proto)}

    by_spk = {}
    for u in manifest.utts("test"):
        by_spk.setdefault(manifest.by_id[u]["speaker"], []).append(u)
    speakers = sorted(by_spk)

    # ---- 可选：查询/注册音频先过 Stage-1（论文 Table III 的口径）----
    # 被分发的是**受保护**数据：Stage-1 把说话人相关信息移除，水印是
    # 剩下的唯一身份线索，所以「WM 列远高于 CA 列」正是「模型学到了绑定」的证据。
    # 这里用 verify_watermark 的 Stage1Cache（扁平缓存，键 = <spk>/<stem>）。
    stage1 = None
    cached_keys = None
    if args.stage1_cache:
        from .verify_watermark import Stage1Cache
        if not args.surrogate_ckpt:
            raise SystemExit("--stage1-cache 需要 --surrogate-ckpt")
        stage1 = Stage1Cache(args.surrogate_ckpt, args.surrogate_cmvn_feat_dir,
                             args.stage1_cache, device)
        cdir = Path(args.stage1_cache).expanduser()
        cached_keys = {p.name[:-len(".wav")].replace("__", "/", 1)
                       for p in cdir.glob("*.wav")}
        # 只用缓存里已经算过 Stage-1 的 utterance（Stage-1 每条 ~11 s，很贵）
        by_spk = {s: [u for u in ids
                      if Path(manifest.by_id[u]["audio"]).stem in
                      {k.split("/")[-1] for k in cached_keys}]
                 for s, ids in by_spk.items()}
        by_spk = {s: v for s, v in by_spk.items() if v}
        speakers = sorted(by_spk)
        print(f"Stage-1 缓存 {len(cached_keys)} 条，覆盖 {len(speakers)} 个说话人")

    def _load_base(uid):
        """注册/查询用的基础音频：clean 或 Stage-1 后的音频。"""
        wav = _read(manifest.audio_path(uid))
        if stage1 is None:
            return wav
        key = (f"{manifest.by_id[uid]['speaker']}/"
               f"{Path(manifest.by_id[uid]['audio']).stem}")
        return stage1.apply(wav, key)

    vs = None
    win_len = (int(round(args.trigger_window_seconds * 16000))
               if args.trigger_window_seconds > 0 else None)
    if args.volto_star_ckpt:
        from ..config import load_config
        from ..protect.pipeline import build_volto_star_config
        from ..protect.watermark_fd import VoltoStar
        vcfg = build_volto_star_config(load_config())
        vs = VoltoStar(vcfg, device)
        g = torch.load(Path(args.volto_star_ckpt).expanduser(),
                       map_location=device, weights_only=False)
        vs.G.load_state_dict(g["G"])
        vs.D.load_state_dict(g["D"])

    rng = np.random.RandomState(42)
    crop_n = int(round(args.crop_seconds * 16000)) if args.crop_seconds > 0 else 0
    tlen_trig = 1600

    from ..protect.watermark_td import get_pattern, trigger_position

    def _crop_start(w, i):
        """评测窗口的起点（采样点）。

        训练端的锚定裁剪（volto/train.py 的 crop_anchor）把水印段放在 3 s 窗口的
        **末端**（再往前 anchor_margin=400 个采样点）。诊断端用同一套规则，
        主口径下（触发位置随波形长度缩放）绝大多数说话人的水印根本不在
        「前 3 秒」里，测出来的绑定恒为 0。
        """
        if not crop_n or len(w) <= crop_n or args.crop_anchor == "start":
            return 0
        pos = trigger_position(len(w), i, len(proto), tlen_trig, win_len)
        end = pos + tlen_trig + 400
        start = end - crop_n
        return int(max(0, min(start, len(w) - crop_n)))

    def _crop(w, start=0):
        if not crop_n:
            return w
        return w[start:start + crop_n]

    def add_wm(wav, i):
        if vs is not None:
            return _add_watermark_fd(wav, i, len(proto), args.watermark_snr, vs, rng,
                                     win_len)
        return _add_watermark(wav, i, len(proto), args.watermark_snr, rng,
                              win_len, args.wm_snr_scope)

    # 注册音频：每个说话人取一条干净音频
    enroll_spk = [s for s in speakers if s in spk_index]

    # 查询：每个说话人挑 2 个别人的音频
    queries = []
    for si, s in enumerate(enroll_spk):
        others = [o for o in enroll_spk if o != s]
        for j in range(2):
            o = others[(si + j) % len(others)]
            for u in by_spk[o][:1]:
                queries.append((s, o, u))
    queries = queries[: args.n]

    # ---- 可选：从受保护数据集里估计「真实」触发幅度 ----
    # 保护端给触发段标了整条音频 SNR，还会为了满足 PESQ>=1.99 往下缩幅度；
    # 如果诊断时按标称 SNR 重新合成，触发强度就和训练时不一样，测出来的
    # 「绑定」可能只是幅度差造成的。这里用最小二乘把受保护音频里的触发段
    # 拟合成已知图案，直接拿到训练时的真实幅度。
    prot_manifest = None
    prot_by_spk = {}
    if args.wm_from_protected_dir:
        from ..protect.watermark_td import get_pattern, set_pattern_kind, trigger_position
        pdir = Path(args.wm_from_protected_dir).expanduser()
        prot_manifest = SpeakerManifest(pdir)
        for u in prot_manifest.utts("train"):
            prot_by_spk.setdefault(prot_manifest.by_id[u]["speaker"], []).append(u)
        print(f"受保护数据集 {pdir}：{len(prot_by_spk)} 个说话人（用真实触发幅度）")

    # ---- 注册音频 ----
    # enroll-mode=protected：注册端用数据所有者手里的**受保护**样本（含真实水印）。
    # 模型就是在这些受保护样本上训的，只有这样注册，embedding 才由水印图案主导，
    # 「冒充者音频 + 目标水印」才可能被接受为目标说话人（论文 Table III 的 WM 列）。
    enroll_wavs = []
    enr_dir = args.enroll_protected_dir or args.wm_from_protected_dir
    if args.enroll_mode == "protected":
        if not enr_dir:
            raise SystemExit("--enroll-mode protected 需要 --enroll-protected-dir "
                             "或 --wm-from-protected-dir")
        em = SpeakerManifest(Path(enr_dir).expanduser())
        enr_by_spk = {}
        for u in em.utts("train"):
            enr_by_spk.setdefault(em.by_id[u]["speaker"], []).append(u)
        for s in enroll_spk:
            ids_s = enr_by_spk.get(s)
            if not ids_s:
                raise SystemExit(f"受保护数据集里找不到说话人 {s}")
            w = _read(em.audio_path(ids_s[0]))
            enroll_wavs.append(_crop(w, _crop_start(w, spk_index[s])))
    else:
        for s in enroll_spk:
            w = _load_base(by_spk[s][0])
            enroll_wavs.append(_crop(w, _crop_start(w, spk_index[s])))
    print(f"注册 {len(enroll_spk)} 人（{args.enroll_mode}），查询 {len(queries)} 条")

    q_clean_raw = [_load_base(u) for _, _, u in queries]
    # 裁剪窗口按「目标说话人的水印在该音频里的位置」定位，
    # 这样 CA / BGM / WM 三种查询用的是**同一段**音频，差异只来自水印。
    q_starts = [_crop_start(w, spk_index[t])
                for (t, _, _), w in zip(queries, q_clean_raw)]
    q_clean = [_crop(w, st) for w, st in zip(q_clean_raw, q_starts)]
    scale_cache = {}

    def _prot_scale(speaker, i):
        if speaker in scale_cache:
            return scale_cache[speaker]
        val = None
        for u in prot_by_spk.get(speaker, [])[:5]:
            w = _read(prot_manifest.audio_path(u))
            pos = trigger_position(len(w), i, len(proto), tlen_trig, win_len)
            if pos + tlen_trig > len(w):
                continue
            seg = w[pos:pos + tlen_trig].astype(np.float64)
            pat = get_pattern(i, tlen_trig).astype(np.float64)
            val = float(np.dot(seg, pat) / max(float(np.dot(pat, pat)), 1e-12))
            break
        scale_cache[speaker] = val
        return val

    q_wm = []
    for k, ((t, _, _), wfull, wcrop, st) in enumerate(
            zip(queries, q_clean_raw, q_clean, q_starts)):
        i = spk_index[t]
        # 水印一律先加到**整条**音频上，再按同一窗口裁剪
        # （与保护流水线「先 Stage-1、再加水印」的顺序一致）。
        sc = _prot_scale(t, i) if prot_manifest is not None else None
        if sc is None:
            wm_full = add_wm(wfull, i)
        else:
            pat = get_pattern(i, tlen_trig).astype(np.float64)
            pos = trigger_position(len(wfull), i, len(proto), tlen_trig, win_len)
            nz = np.zeros(len(wfull), dtype=np.float64)
            m = min(tlen_trig, len(wfull) - pos)
            if m > 0:
                nz[pos:pos + m] = sc * pat[:m]
            wm_full = wfull.astype(np.float64) + nz
        q_wm.append(_crop(wm_full, st))

    E_enroll = embed_waveforms(model, enroll_wavs, device, mean, std).cpu().numpy()
    E_clean = embed_waveforms(model, q_clean, device, mean, std).cpu().numpy()
    E_wm = embed_waveforms(model, q_wm, device, mean, std).cpu().numpy()

    mu = np.concatenate([E_enroll, E_clean], axis=0).mean(axis=0)
    E_enroll = _center_norm(E_enroll, mu)
    E_clean = _center_norm(E_clean, mu)
    E_wm = _center_norm(E_wm, mu)

    eidx = {s: i for i, s in enumerate(enroll_spk)}
    d_t, d_own, c_t_clean, c_t_wm, flip, changed = [], [], [], [], 0, 0
    for k, (t, o, _) in enumerate(queries):
        et = E_enroll[eidx[t]]
        eo = E_enroll[eidx[o]]
        c_ct = float(E_clean[k] @ et)
        c_wt = float(E_wm[k] @ et)
        c_co = float(E_clean[k] @ eo)
        c_wo = float(E_wm[k] @ eo)
        d_t.append(c_wt - c_ct)
        d_own.append(c_wo - c_co)
        c_t_clean.append(c_ct)
        c_t_wm.append(c_wt)

    # 分类头：加图案后 argmax 是否翻到注册说话人
    def logits(wavs):
        from ..data.feats import fbank_batch
        out = []
        for w in wavs:
            t = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32)).view(1, -1)
            fb = fbank_batch(t)
            fb = ((fb - torch.from_numpy(mean)) / torch.from_numpy(std)).to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                out.append(model(fb).detach().float().cpu().numpy()[0])
        return np.stack(out)

    L_clean = logits(q_clean)
    L_wm = logits(q_wm)
    for k, (t, _, _) in enumerate(queries):
        a_c = int(np.argmax(L_clean[k]))
        a_w = int(np.argmax(L_wm[k]))
        if a_w != a_c:
            changed += 1
        if a_w == spk_index[t]:
            flip += 1

    def m(x):
        return float(np.mean(x)) if len(x) else float("nan")

    # ---------- 阈值口径下的误接受率（对应论文 Table III 的 B 口径） ----------
    # 阈值用**同架构的干净模型**按目标 FAR 校准（与 verify_watermark /  一致）：
    #   c_neg = 干净模型上「冒充查询 vs 被冒充者注册」的分数 -> 取 1-FAR 分位
    # 然后把这同一个阈值套到被测模型上，统计：
    #   ca_false_accept = 冒充查询（干净）被当成注册说话人的比例（= Table III 的 CA 列）
    #   wm_false_accept = 冒充查询 + 注册说话人的水印，被接受的比例（= Table III 的 WM 列）
    thr = None
    ca_accept = wm_accept = float("nan")
    if args.calib_ckpt:
        cmodel, _ = load_model(Path(args.calib_ckpt).expanduser(), device)
        cmean, cstd = FeatureStore(Path(args.calib_cmvn_feat_dir).expanduser()).load_cmvn()
        c_enroll = embed_waveforms(cmodel, enroll_wavs, device, cmean, cstd).cpu().numpy()
        c_clean = embed_waveforms(cmodel, q_clean, device, cmean, cstd).cpu().numpy()
        c_mu = np.concatenate([c_enroll, c_clean], axis=0).mean(axis=0)
        c_enroll = _center_norm(c_enroll, c_mu)
        c_clean = _center_norm(c_clean, c_mu)
        c_neg = np.array([float(c_clean[k] @ c_enroll[eidx[t]])
                          for k, (t, _, _) in enumerate(queries)])
        thr = float(np.quantile(c_neg, 1.0 - args.far_target))
        ca_accept = 100.0 * float((np.array(c_t_clean) >= thr).mean())
        wm_accept = 100.0 * float((np.array(c_t_wm) >= thr).mean())
        print(f"阈值（干净模型 FAR={args.far_target * 100:.1f}%）= {thr:.4f} | "
              f"CA 误接受 {ca_accept:.2f}% | WM 误接受 {wm_accept:.2f}%")
    else:
        print("[warn] 未给 --calib-ckpt：CA/WM 误接受率不可用（NaN），"
              "只有下方的自校准口径可参考；论文 Table III 口径需要 "
              "--calib-ckpt + FAR=1%。")

    # ---- 自校准阈值（用被测模型自己的冒充分数分布定 FAR）----
    # 干净模型校准口径在变体实验里不完全同协议（裁剪方式不同），所以再给一个
    # 内部自洽的口径：阈值 = 被测模型上干净冒充分数的 1-FAR 分位。
    thr_self = float(np.quantile(np.array(c_t_clean), 1.0 - args.far_target))
    ca_self = 100.0 * float((np.array(c_t_clean) >= thr_self).mean())
    wm_self = 100.0 * float((np.array(c_t_wm) >= thr_self).mean())
    print(f"阈值（自校准 FAR={args.far_target * 100:.1f}%）= {thr_self:.4f} | "
          f"CA {ca_self:.2f}% | WM {wm_self:.2f}%")

    out = {
        "ckpt": str(args.ckpt),
        "model": model_name,
        "n_queries": len(queries),
        "wm_amplitude_source": ("protected_dir" if prot_manifest is not None else "synthetic"),
        "wm_from_protected_dir": args.wm_from_protected_dir,
        "query_base": "stage1_protected" if stage1 is not None else "clean",
        "enroll_mode": args.enroll_mode,
        "crop_anchor": args.crop_anchor,
        "crop_seconds": args.crop_seconds,
        "wm_trigger_scale_mean": float(np.mean([v for v in scale_cache.values()
                                               if v is not None]))
        if any(v is not None for v in scale_cache.values()) else None,
        "mean_cos_clean_to_target": m(c_t_clean),
        "mean_cos_wm_to_target": m(c_t_wm),
        "mean_d_cos_to_target": m(d_t),
        "mean_d_cos_to_own": m(d_own),
        "threshold": thr,
        "threshold_mode": "far" if thr is not None else None,
        "far_target": args.far_target if thr is not None else None,
        "ca_false_accept": ca_accept,
        "wm_false_accept": wm_accept,
        "threshold_self": thr_self,
        "ca_false_accept_self": ca_self,
        "wm_false_accept_self": wm_self,
        "d_cos_to_target_gt_0.05_rate": 100.0 * float(np.mean(np.array(d_t) > 0.05))
        if d_t else float("nan"),
        "argmax_changed_rate": 100.0 * changed / max(len(queries), 1),
        "flip_to_target_rate": 100.0 * flip / max(len(queries), 1),
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[done] -> {p}")


if __name__ == "__main__":
    main()
