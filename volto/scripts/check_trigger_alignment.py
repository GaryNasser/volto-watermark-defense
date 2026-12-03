"""检查受保护数据集里的水印触发段是否落在预期位置、强度是多少。

做法：受保护音频 − Stage-1 缓存音频 = 水印段（时域高斯残差）。
  * 位置：残差能量最大的时刻换算成「窗口内第几段」，与说话人序号比对；
  * 强度：用最小二乘把残差拟合成已知图案 class_trigger_pattern(i)，
    得到该条样本真实的触发幅度，以及触发段的局部 SNR。

用法：
    python -m volto.scripts.check_trigger_alignment \
        --data-dir ~/data/volto/VoxCeleb1_volto_plus_v2 \
        --cache-dir ~/data/volto/cache/stage1 \
        --window-seconds 2.9 --n 400
"""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from ..protect.watermark_td import get_pattern, set_pattern_kind, trigger_position


def _rows(ds: Path):
    mpath = ds / "manifest.jsonl"
    if mpath.exists():
        rows = [json.loads(l) for l in mpath.read_text(encoding="utf-8").splitlines()
                if l.strip()]
        return rows, sorted({r["speaker"] for r in rows})
    # 数据集还在生成：直接扫音频目录
    spk_dirs = sorted(p.name for p in (ds / "audio").iterdir() if p.is_dir())
    rows = [{"utt_id": f"{spk}/{f.name}", "speaker": spk, "audio": f"audio/{spk}/{f.name}"}
            for spk in spk_dirs for f in sorted((ds / "audio" / spk).glob("*.wav"))]
    return rows, spk_dirs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="~/data/volto/VoxCeleb1_volto_plus_v2")
    ap.add_argument("--cache-dir", default="~/data/volto/cache/stage1")
    ap.add_argument("--window-seconds", type=float, default=2.9,
                    help="触发位置锚定的窗口长度（秒）；0 = 按整条波形等分")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--trigger-seconds", type=float, default=0.1)
    ap.add_argument("--kind", default="white", choices=["white", "spectral"],
                    help="图案种类（保护端用的是什么就填什么）")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    set_pattern_kind(args.kind)

    ds = Path(args.data_dir).expanduser()
    cache = Path(args.cache_dir).expanduser()
    rows, proto = _rows(ds)
    spk_idx = {s: i for i, s in enumerate(proto)}
    n_spk = max(len(proto), 1)
    win = int(round(args.window_seconds * 16000)) if args.window_seconds > 0 else None
    tlen = int(round(args.trigger_seconds * 16000))

    hits = checked = 0
    errs = []
    local_snr = []
    scales = []
    for r in rows[:args.n]:
        cpath = cache / r["speaker"] / (Path(r["audio"]).stem + ".wav")
        if not cpath.exists():
            continue
        wav, sr = sf.read(str(ds / r["audio"]), dtype="float32")
        base, _ = sf.read(str(cpath), dtype="float32")
        n = min(len(wav), len(base))
        res = (wav[:n] - base[:n]).astype(np.float64)
        fr = sr // 100
        k = (len(res) // fr) * fr
        if k < fr:
            continue
        e = (res[:k].reshape(-1, fr) ** 2).sum(axis=1)
        if e.max() <= 0:
            continue
        top = int(np.argmax(e))
        t = top * 0.01
        i = spk_idx[r["speaker"]]
        expect = (args.window_seconds * (i + 0.5) / n_spk if win else
                  (n / sr) * (i + 0.5) / n_spk)
        checked += 1
        if abs(t - expect) < 0.06:
            hits += 1
        elif len(errs) < 10:
            errs.append((r["utt_id"], i, round(t, 3), round(expect, 3)))

        # 触发幅度（最小二乘拟合已知图案）与局部 SNR
        pos = trigger_position(n, i, n_spk, tlen, win)
        if pos + tlen <= n:
            seg = res[pos:pos + tlen]
            pat = get_pattern(i, tlen).astype(np.float64)
            s = float(np.dot(seg, pat) / max(float(np.dot(pat, pat)), 1e-12))
            scales.append(s)
            sig = base[pos:pos + tlen].astype(np.float64)
            sp = float(np.sum(sig ** 2))
            npow = float(np.sum((s * pat) ** 2))
            if sp > 0 and npow > 0:
                local_snr.append(10.0 * np.log10(sp / npow))

    out = {
        "dataset": str(ds),
        "n_checked": checked,
        "position_hit_rate": 100.0 * hits / max(checked, 1),
        "window_seconds": args.window_seconds,
        "n_speakers": n_spk,
        "trigger_scale_mean": float(np.mean(scales)) if scales else None,
        "trigger_scale_median": float(np.median(scales)) if scales else None,
        "trigger_local_snr_mean": float(np.mean(local_snr)) if local_snr else None,
        "trigger_local_snr_median": float(np.median(local_snr)) if local_snr else None,
        "mismatches": errs,
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[done] -> {p}")


if __name__ == "__main__":
    main()
