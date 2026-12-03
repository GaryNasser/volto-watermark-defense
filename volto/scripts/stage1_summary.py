"""汇总 Stage-1 缓存的音质/保护强度统计。

读取 <cache-dir>/stage1_log_shard*.jsonl（stage1_cache.py 写的），输出：
  * 相似度（辅助模型余弦）分布：达成误识别（<0.6）的比例
  * PESQ / SNR 分布：论文的判据是 PESQ > 1.99、SNR > 6 dB
  * ACO 是否回退到纵向裁剪的比例

用法：
    python -m volto.scripts.stage1_summary --cache-dir ~/data/volto/cache/stage1
"""

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default="~/data/volto/cache/stage1")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    cache = Path(args.cache_dir).expanduser()
    rows = []
    for p in sorted(cache.glob("stage1_log_shard*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        print("[warn] 没有日志")
        return

    def col(k):
        return np.array([r.get(k, np.nan) for r in rows], dtype=float)

    aco_sim, long_sim = col("aco_sim"), col("long_sim")
    pesq, snr = col("pesq"), col("snr")
    found, fallback = col("found"), col("fallback")
    n_bins = col("n_aco_bins")

    def stat(name, a):
        a = a[np.isfinite(a)]
        if not len(a):
            print(f"{name}: 空")
            return
        print(f"{name}: n={len(a)} mean={a.mean():.3f} p05={np.percentile(a, 5):.3f} "
              f"median={np.median(a):.3f} p95={np.percentile(a, 95):.3f} "
              f"min={a.min():.3f} max={a.max():.3f}")

    print(f"== Stage-1 统计（{len(rows)} 条）==")
    stat("ACO 相似度", aco_sim)
    stat("纵向相似度", long_sim)
    stat("PESQ", pesq)
    stat("SNR(dB)", snr)
    stat("移除频带数", n_bins)
    print(f"相似度 < 0.6（达成误识别）: {(aco_sim < 0.6).mean() * 100:.1f}%")
    print(f"PESQ > 1.99: {(pesq > 1.99).mean() * 100:.1f}%")
    print(f"SNR > 6 dB: {(np.isfinite(snr) & (snr > 6)).mean() * 100:.1f}%")
    print(f"两者同时满足: {((aco_sim < 0.6) & (pesq > 1.99) & (snr > 6)).mean() * 100:.1f}%")
    print(f"ACO 回退到纵向裁剪: {np.nanmean(fallback) * 100:.1f}%")

    if args.out:
        Path(args.out).expanduser().write_text(json.dumps({
            "n": len(rows),
            "aco_sim_mean": float(np.nanmean(aco_sim)),
            "aco_sim_p05": float(np.nanpercentile(aco_sim, 5)),
            "hit_sim06": float((aco_sim < 0.6).mean()),
            "pesq_mean": float(np.nanmean(pesq)),
            "pesq_p05": float(np.nanpercentile(pesq, 5)),
            "hit_pesq": float((pesq > 1.99).mean()),
            "snr_mean": float(np.nanmean(snr)),
            "snr_p05": float(np.nanpercentile(snr, 5)),
            "hit_snr": float((np.isfinite(snr) & (snr > 6)).mean()),
            "hit_both": float(((aco_sim < 0.6) & (pesq > 1.99) & (snr > 6)).mean()),
        }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
