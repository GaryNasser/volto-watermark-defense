"""测量受保护数据集的 SNR：整条音频口径（论文 Table II 的 SNR 列）+ 触发段口径。

论文的 SNR 定义见正文第 II-C 节：比较音频信号功率与背景噪声功率，
并以 6 dB 为质量下限；Table II 里 Volto+ 的 SNR = 7.96 dB 与正文给出的
「Vox 上水印 SNR = 7.91 dB」一致，而 Table III 里 BGM 混音也要
"match the average SNR of the watermark (7.91 dB)" —— 两处都说明这个 SNR 是
**整条音频**口径：P_noise(total) = P_signal(total) / 10^(SNR/10)。

本脚本对每个受保护数据集逐条计算：
    SNR_whole   = 10·log10( P_orig(total) / P_residual(total) )   <- Table II 口径
    SNR_trigger = 10·log10( P_orig(trigger) / P_residual(trigger) )  （局部，仅供参考）
并写出 quality_trigger.jsonl（含每条的 PESQ / 整条 SNR / 触发段 SNR，便于统一汇总）。

用法：
    python3 -m volto.scripts.quality_trigger \
        --data-dir ~/data/volto/VoxCeleb1 \
        --protected-dir ~/data/volto/VoxCeleb1_volto_plus
"""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from ..data.manifest import SpeakerManifest
from ..protect.watermark_td import trigger_position

SR = 16000


def read_wav(path):
    wav, _ = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    return wav


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="~/data/volto/VoxCeleb1")
    ap.add_argument("--protected-dir", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--trigger-seconds", type=float, default=0.1)
    ap.add_argument("--out", default=None,
                    help="默认写到 <protected-dir>/quality_trigger.jsonl")
    args = ap.parse_args()

    src = SpeakerManifest(Path(args.data_dir).expanduser())
    prot = SpeakerManifest(Path(args.protected_dir).expanduser())
    proto = src.protocol_speakers()
    spk_index = {s: i for i, s in enumerate(proto)}
    n_speakers = len(proto)

    ids = [u for u in src.utts(args.split) if u in prot.by_id]
    rows = []
    for k, u in enumerate(ids):
        o = read_wav(src.audio_path(u))
        p = read_wav(prot.audio_path(u))
        n = min(len(o), len(p))
        o, p = o[:n], p[:n]
        tlen = max(1, min(int(args.trigger_seconds * SR), n))
        idx = spk_index.get(src.by_id[u]["speaker"], 0)
        pos = trigger_position(n, idx, n_speakers, tlen)
        w_o = o[pos:pos + tlen].astype(np.float64)
        w_p = p[pos:pos + tlen].astype(np.float64)
        ps = float(np.sum(w_o ** 2))
        pn = float(np.sum((w_o - w_p) ** 2))
        snr = float(10 * np.log10(max(ps, 1e-20) / max(pn, 1e-20))) if pn > 1e-20 else float("inf")
        p_tot = float(np.sum(o.astype(np.float64) ** 2))
        p_res = float(np.sum((o - p).astype(np.float64) ** 2))
        snr_whole = (float(10 * np.log10(max(p_tot, 1e-20) / max(p_res, 1e-20)))
                     if p_res > 1e-20 else float("inf"))
        rows.append({"utt_id": u, "speaker": src.by_id[u]["speaker"],
                     "trigger_pos": pos, "snr_trigger": snr, "snr_whole": snr_whole})
        if (k + 1) % 1000 == 0:
            print(f"  已处理 {k + 1}/{len(ids)}", flush=True)

    out = Path(args.out).expanduser() if args.out else \
        Path(args.protected_dir).expanduser() / "quality_trigger.jsonl"
    with out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    v = np.array([r["snr_trigger"] for r in rows], dtype=np.float64)
    v = v[np.isfinite(v)]
    w = np.array([r["snr_whole"] for r in rows], dtype=np.float64)
    w = w[np.isfinite(w)]
    print(f"[done] {len(rows)} 条 -> {out}")
    print(f"  整条 SNR（Table II 口径）: mean={w.mean():.2f} dB  min={w.min():.2f}  "
          f"max={w.max():.2f}  (>6 dB 占比 {100 * (w > 6).mean():.2f}%)")
    print(f"  触发段 SNR（局部，参考）: mean={v.mean():.2f} dB  min={v.min():.2f}  "
          f"max={v.max():.2f}")


if __name__ == "__main__":
    main()
