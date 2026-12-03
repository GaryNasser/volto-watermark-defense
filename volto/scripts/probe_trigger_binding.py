"""直接探测「水印图案 -> 说话人」的绑定强度（backdoor 式探测）。

思路：论文说 Volto+ 是「backdoor-based embedding to inject **class-specific**
watermarks」，模型被引导去学图案而不是身份。所以如果绑定真的成立，那么
**只给模型听那段水印图案**（静音 + 该说话人的触发段），闭集分类头就应该把
它判成那个说话人。

这个探测不受「注册用什么音频」「阈值怎么定」影响，是最干净的绑定度量：
  * trigger-only  ：静音 + 触发段（落在训练时的位置、用训练时的真实幅度）
  * trigger+bg    ：别的说话人的语音（Stage-1 后）+ 触发段，模拟冒充者场景

用法：
    python -m volto.scripts.probe_trigger_binding \
        --ckpt ~/data/volto/runs/tdnn_volto_plus_v2_closed/best.pt \
        --cmvn-feat-dir ~/data/volto/features/VoxCeleb1_volto_plus_v2 \
        --trigger-window-seconds 2.9 --crop-seconds 3.0 \
        --wm-from-protected-dir ~/data/volto/VoxCeleb1_volto_plus_v2
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..data.feats import FeatureStore, fbank_batch
from ..data.manifest import SpeakerManifest
from ..embed import load_model
from ..protect.watermark_td import get_pattern, set_pattern_kind, trigger_position
from .diagnose_watermark import _read
from .verify_watermark import Stage1Cache


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", default="~/data/volto/VoxCeleb1")
    ap.add_argument("--cmvn-feat-dir", default="~/data/volto/features/VoxCeleb1_clean")
    ap.add_argument("--wm-from-protected-dir", default=None,
                    help="从受保护数据集里拟合真实触发幅度（强烈建议给）")
    ap.add_argument("--trigger-window-seconds", type=float, default=0.0)
    ap.add_argument("--crop-seconds", type=float, default=0.0)
    ap.add_argument("--trigger-seconds", type=float, default=0.1)
    ap.add_argument("--stage1-cache", default=None)
    ap.add_argument("--surrogate-ckpt", default=None)
    ap.add_argument("--bg", action="store_true",
                    help="额外做「别的说话人的语音 + 触发段」的探测")
    ap.add_argument("--out", default=None)
    ap.add_argument("--kind", default="white", choices=["white", "spectral"],
                    help="水印图案种类（保护端用的是什么就填什么）")
    ap.add_argument("--offsets", type=int, default=5,
                    help="每个说话人在裁剪窗口里试几个触发位置（训练时裁剪窗口"
                         "是随机落在能覆盖水印段的位置上，所以位置不固定）")
    args = ap.parse_args()
    set_pattern_kind(args.kind)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_model(Path(args.ckpt).expanduser(), device)
    print(f"模型 {ckpt.get('model_name', '?')} <- {args.ckpt}")

    manifest = SpeakerManifest(Path(args.data_dir).expanduser())
    mean, std = FeatureStore(Path(args.cmvn_feat_dir).expanduser()).load_cmvn()
    proto = manifest.protocol_speakers()
    spk_index = {s: i for i, s in enumerate(proto)}

    tlen = int(round(args.trigger_seconds * 16000))
    crop_n = int(round(args.crop_seconds * 16000)) if args.crop_seconds > 0 else 0
    win_len = (int(round(args.trigger_window_seconds * 16000))
               if args.trigger_window_seconds > 0 else None)

    # ---- 真实触发幅度（最小二乘拟合受保护数据）----
    scale = {}
    if args.wm_from_protected_dir:
        pdir = Path(args.wm_from_protected_dir).expanduser()
        pm = SpeakerManifest(pdir)
        by_spk = {}
        for u in pm.utts("train"):
            by_spk.setdefault(pm.by_id[u]["speaker"], []).append(u)
        for s, ids in by_spk.items():
            if s not in spk_index:
                continue
            for u in ids[:5]:
                w = _read(pm.audio_path(u))
                pos = trigger_position(len(w), spk_index[s], len(proto), tlen, win_len)
                if pos + tlen > len(w):
                    continue
                seg = w[pos:pos + tlen].astype(np.float64)
                pat = get_pattern(spk_index[s], tlen).astype(np.float64)
                scale[s] = float(np.dot(seg, pat) / max(float(np.dot(pat, pat)), 1e-12))
                break
        vals = [v for v in scale.values() if v is not None]
        print(f"真实触发幅度：{len(vals)} 个说话人，均值 {np.mean(vals):.4f}")

    def make_trigger_wav(speaker, length, offset=None):
        """offset 给定时，把触发段放在窗口内的 offset 采样点处（模拟训练裁剪）。"""
        i = spk_index[speaker]
        pat = get_pattern(i, tlen).astype(np.float64)
        sc = scale.get(speaker, 1.0)
        w = np.zeros(length, dtype=np.float64)
        if offset is None:
            pos = trigger_position(length, i, len(proto), tlen, win_len)
        else:
            pos = int(offset)
        m = min(tlen, length - pos)
        if m > 0:
            w[pos:pos + m] = sc * pat[:m]
        return w

    def logits(wavs):
        out = []
        for w in wavs:
            t = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32)).view(1, -1)
            fb = fbank_batch(t)
            fb = ((fb - torch.from_numpy(mean)) / torch.from_numpy(std)).to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                out.append(model(fb).detach().float().cpu().numpy()[0])
        return np.stack(out)

    speakers = [s for s in proto if s in spk_index]
    length = crop_n if crop_n else 16000 * 3

    # ---- 探测 1：静音 + 触发段（多个窗口内位置）----
    # 训练时裁剪窗口是随机落在「能覆盖水印段」的位置上，所以触发段在窗口里的
    # 相对位置并不固定；模型如果学到的是**图案**（而不是位置），那么任意位置
    # 都应该能命中。这里对每个说话人试若干个位置，报告均值与最好位置。
    hits, tops = [], []
    offsets_list = [None]
    if args.offsets > 1:
        offsets_list += [int(round((length - tlen) * (k + 1) / (args.offsets + 1)))
                          for k in range(args.offsets - 1)]
    best_hit = best_top = 0
    for off in offsets_list:
        wavs = [make_trigger_wav(s, length, off) for s in speakers]
        L = logits(wavs)
        pred = L.argmax(axis=1)
        h = sum(1 for k, s in enumerate(speakers) if pred[k] == spk_index[s])
        t3 = sum(1 for k, s in enumerate(speakers)
                 if spk_index[s] in np.argsort(-L[k])[:3])
        hits.append(100.0 * h / len(speakers))
        tops.append(100.0 * t3 / len(speakers))
        best_hit = max(best_hit, h)
        best_top = max(best_top, t3)
    hit_rate = float(np.mean(hits))
    top3_rate = float(np.mean(tops))
    print(f"trigger-only：top1 均值 {hit_rate:.1f}%（最好位置 {100.0*best_hit/len(speakers):.1f}%），"
          f"top3 均值 {top3_rate:.1f}%（最好位置 {100.0*best_top/len(speakers):.1f}%）")

    res = {"ckpt": str(args.ckpt), "model": ckpt.get("model_name", "?"),
           "n_speakers": len(speakers), "trigger_seconds": args.trigger_seconds,
           "kind": args.kind,
           "trigger_only_top1_rate": hit_rate,
           "trigger_only_top3_rate": top3_rate,
           "trigger_only_top1_best_offset": 100.0 * best_hit / len(speakers),
           "trigger_only_top3_best_offset": 100.0 * best_top / len(speakers),
           "trigger_only_offsets": args.offsets,
           "wm_trigger_scale_mean": float(np.mean(list(scale.values()))) if scale else None,
           "enroll_mode": "none", "query_base": "synthetic"}

    # ---- 探测 2：别人的语音（Stage-1 后）+ 触发段 ----
    if args.bg:
        if not args.stage1_cache:
            raise SystemExit("--bg 需要 --stage1-cache")
        stage1 = Stage1Cache(Path(args.surrogate_ckpt).expanduser(),
                             Path(args.cmvn_feat_dir).expanduser(),
                             Path(args.stage1_cache).expanduser(), device)
        by_spk = {}
        for u in manifest.utts("test"):
            by_spk.setdefault(manifest.by_id[u]["speaker"], []).append(u)
        bg_wavs, bg_targets = [], []
        for k, s in enumerate(speakers):
            others = [o for o in speakers if o != s]
            o = others[k % len(others)]
            u = by_spk.get(o, [None])[0]
            if u is None:
                continue
            w = _read(manifest.audio_path(u))
            key = (f"{manifest.by_id[u]['speaker']}/"
                   f"{Path(manifest.by_id[u]['audio']).stem}")
            w = stage1.apply(w, key)
            if crop_n:
                w = w[:crop_n]
            tw = make_trigger_wav(s, len(w))
            bg_wavs.append(w[:len(tw)] + tw)
            bg_targets.append(spk_index[s])
        L2 = logits(bg_wavs)
        pred2 = L2.argmax(axis=1)
        hit2 = sum(1 for k, t in enumerate(bg_targets) if pred2[k] == t)
        print(f"trigger+他人语音：top1 命中 {hit2}/{len(bg_targets)} "
              f"({100.0*hit2/max(len(bg_targets),1):.1f}%)")
        res["trigger_bg_top1"] = hit2
        res["trigger_bg_top1_rate"] = 100.0 * hit2 / max(len(bg_targets), 1)
        res["query_base"] = "stage1_protected"

    print(json.dumps(res, ensure_ascii=False, indent=2))
    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[done] -> {p}")


if __name__ == "__main__":
    main()
