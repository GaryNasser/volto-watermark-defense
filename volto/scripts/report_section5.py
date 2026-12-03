"""汇总实验记录第 5 节「结果」所需的全部数据。

覆盖 report.py / report_table3.py 之外的统计项：
  * Stage-1 保护效果（达标率、相似度、移除的频带数）
  * 生成耗时（论文 Table IV 口径：特征移除 + 水印嵌入）
  * 水印绑定诊断（results/diag/*.json）
  * 数据集规模统计

输出：results/section5_data.md
"""

import argparse
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA_DIRS = {
    "clean": "VoxCeleb1",
    "stage1": "VoxCeleb1_stage1",
    "volto_plus": "VoxCeleb1_volto_plus",
    "volto_star": "VoxCeleb1_volto_star",
    "sn": "VoxCeleb1_sn",
    "cuda": "VoxCeleb1_cuda",
    "volto_plus_v2": "VoxCeleb1_volto_plus_v2",
    "volto_plus_v3": "VoxCeleb1_volto_plus_v3",
    "volto_plus_v4": "VoxCeleb1_volto_plus_v4",
    "volto_plus_v5": "VoxCeleb1_volto_plus_v5",
    "volto_plus_v6": "VoxCeleb1_volto_plus_v6",
}


def _jsonl(path):
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    return rows


def _mean(xs):
    xs = [float(x) for x in xs if x is not None and x == x]
    return statistics.fmean(xs) if xs else float("nan")


def _f(v, nd=2):
    """把 nan / inf 渲染成人读得懂的形式。"""
    if v is None:
        return "-"
    v = float(v)
    if v != v:
        return "-"
    if v == float("inf"):
        return "∞"
    if v == float("-inf"):
        return "−∞"
    return f"{v:.{nd}f}"


def stage1_stats(data_root, method):
    d = Path(data_root).expanduser() / DATA_DIRS.get(method, method)
    rows = _jsonl(d / "quality.jsonl")
    if not rows:
        return None
    g = lambda k: [r.get(k) for r in rows]
    pesq = [v for v in g("pesq_vs_orig") if v is not None and v == v]
    snr = [v for v in g("snr_vs_orig") if v is not None and v == v]
    # 触发段局部 SNR（quality_trigger.jsonl）
    trows = _jsonl(d / "quality_trigger.jsonl")
    snr_trig = [float(r["snr_trigger"]) for r in trows
                if r.get("snr_trigger") is not None and r["snr_trigger"] == r["snr_trigger"]]
    wm_snr = [float(r["watermark_snr_db"]) for r in rows
              if r.get("watermark_snr_db") is not None and r["watermark_snr_db"] == r["watermark_snr_db"]]
    long_sim = [v for v in g("long_sim") if v is not None and v == v]
    aco_sim = [v for v in g("aco_sim") if v is not None and v == v]
    aco_pesq = [v for v in g("aco_pesq") if v is not None and v == v]
    bins = [v for v in g("n_aco_bins") if v is not None and v == v]
    def _q(xs, q):
        if not xs:
            return float("nan")
        s = sorted(xs)
        return s[min(len(s) - 1, int(q * len(s)))]

    out = {
        "n": len(rows),
        "pesq_mean": _mean(pesq), "pesq_median": _q(pesq, 0.5),
        "pesq_min": min(pesq) if pesq else float("nan"),
        "pesq_rate_199": 100.0 * sum(1 for v in pesq if v > 1.99) / len(pesq) if pesq else float("nan"),
        "snr_mean": _mean(snr), "snr_median": _q(snr, 0.5),
        "snr_min": min(snr) if snr else float("nan"),
        "snr_rate_6": 100.0 * sum(1 for v in snr if v > 6) / len(snr) if snr else float("nan"),
        "long_sim_mean": _mean(long_sim),
        "long_sim_rate_06": 100.0 * sum(1 for v in long_sim if v < 0.6) / len(long_sim) if long_sim else float("nan"),
        "aco_sim_mean": _mean(aco_sim),
        "aco_sim_rate_06": 100.0 * sum(1 for v in aco_sim if v < 0.6) / len(aco_sim) if aco_sim else float("nan"),
        "aco_pesq_mean": _mean(aco_pesq),
        "n_aco_bins_mean": _mean(bins),
        "fallback_rate": 100.0 * sum(1 for r in rows if r.get("fallback")) / len(rows),
        "wm_snr_mean": _mean(g("watermark_snr_db")),
        "snr_trigger_mean": _mean(snr_trig),
        "snr_trigger_median": _q(snr_trig, 0.5),
        "wm_snr_target_mean": _mean(wm_snr),
    }
    return out


def timing_stats(data_root, method):
    p = Path(data_root).expanduser() / DATA_DIRS.get(method, method) / "timing.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def stage1_cache_stats(data_root):
    """Stage-1 缓存日志（stage1_log_shard*.jsonl）里的保护强度统计。

    纵向裁剪相似度、ACO 后相似度、移除频带数、兜底比例只记在 Stage-1 缓存
    的日志里（受保护数据集的 quality.jsonl 只有 PESQ/SNR）。
    """
    cache = Path(data_root).expanduser() / "cache" / "stage1"
    rows = []
    for p in sorted(cache.glob("stage1_log_shard*.jsonl")):
        rows += _jsonl(p)
    if not rows:
        return None
    g = lambda k: [r.get(k) for r in rows]
    long_sim = [v for v in g("long_sim") if v is not None and v == v]
    aco_sim = [v for v in g("aco_sim") if v is not None and v == v]
    bins = [v for v in g("n_aco_bins") if v is not None and v == v]
    pesq = [v for v in g("pesq") if v is not None and v == v]
    snr = [v for v in g("snr") if v is not None and v == v]
    return {
        "n": len(rows),
        "long_sim_mean": _mean(long_sim),
        "long_sim_rate_06": 100.0 * sum(1 for v in long_sim if v < 0.6) / len(long_sim) if long_sim else float("nan"),
        "aco_sim_mean": _mean(aco_sim),
        "aco_sim_rate_06": 100.0 * sum(1 for v in aco_sim if v < 0.6) / len(aco_sim) if aco_sim else float("nan"),
        "aco_sim_p05": sorted(aco_sim)[max(0, int(0.05 * len(aco_sim)) - 1)] if aco_sim else float("nan"),
        "n_aco_bins_mean": _mean(bins),
        "fallback_rate": 100.0 * sum(1 for r in rows if r.get("fallback")) / len(rows),
        "pesq_mean": _mean(pesq),
        "pesq_rate_199": 100.0 * sum(1 for v in pesq if v > 1.99) / len(pesq) if pesq else float("nan"),
        "snr_mean": _mean(snr),
        "snr_rate_6": 100.0 * sum(1 for v in snr if v > 6) / len(snr) if snr else float("nan"),
    }


def _stage1_cold_seconds(data_root):
    """Stage-1 冷启动的单条耗时。

    缓存日志里的 elapsed 是**该分片开始以来的累计时间**，所以单条耗时要用
    相邻两条记录的时间差来估计。
    """
    cache = Path(data_root).expanduser() / "cache" / "stage1"
    diffs = []
    for p in sorted(cache.glob("stage1_log_shard*.jsonl")):
        el = [float(r["elapsed"]) for r in _jsonl(p) if r.get("elapsed") is not None]
        for a, b in zip(el, el[1:]):
            d = b - a
            if d > 0:
                diffs.append(d)
    if not diffs:
        return None
    diffs_sorted = sorted(diffs)
    return {"n": len(diffs), "mean": statistics.fmean(diffs),
            "median": diffs_sorted[len(diffs_sorted) // 2]}


_COMPRESS_RE = re.compile(r"^(tdnn|ecapa|resnetse)_(.+?)_(downsample\d+|mp3\d+|quantize\d+)_closed\.json$")

# 正式口径的水印诊断：<模型>_<方法>_closed_protEnroll.json（锚定裁剪 + 真实幅度）
_CANON_DIAG_RE = re.compile(
    r"^(tdnn|ecapa|resnetse)_(volto_plus|volto_star)_closed_protEnroll\.json$")

#  口径变体（v4/v5/v6）：与正式表格子同协议，只是生成口径不同
_VARIANT_DIAG_RE = re.compile(
    r"^(tdnn|ecapa|resnetse)_(volto_plus)_(v\d+)_closed_protEnroll\.json$")


def _compression_stats(results_dir):
    """收集压缩消融的 6 个结果（clean / volto_plus × 3 种压缩条件）。"""
    out = {}
    for p in sorted(results_dir.glob("*_closed.json")):
        m = _COMPRESS_RE.match(p.name)
        if not m:
            continue
        _, src, cond = m.groups()
        if src not in ("clean", "volto_plus"):
            continue
        try:
            out[(cond, src)] = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
    return out


_COMPRESS_TC_RE = re.compile(
    r"^(tdnn|ecapa|resnetse)_(clean|volto_plus)_(downsample\d+|mp3\d+|quantize\d+)_testcond\.json$")


def _compression_testcond_stats(results_dir):
    """匹配测试条件的压缩消融结果（测试集也做了同样的压缩）。"""
    out = {}
    for p in sorted(results_dir.glob("*_testcond.json")):
        m = _COMPRESS_TC_RE.match(p.name)
        if not m:
            continue
        _, src, cond = m.groups()
        try:
            out[(cond, src)] = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
    return out


def _delta_uncompressed(results_dir, key="eer"):
    """主口径（不压缩）的 volto_plus − clean 差值，作为压缩消融的参照。"""
    try:
        vp = json.loads((results_dir / "tdnn_volto_plus_closed.json").read_text(encoding="utf-8"))
        cl = json.loads((results_dir / "tdnn_clean_closed.json").read_text(encoding="utf-8"))
    except Exception:
        return "-"
    if key == "acc_cls":
        a, v = cl.get("acc_cls"), vp.get("acc_cls")
        if a is None or v is None:
            return "-"
        return f"{v - a:+.2f} pp"
    return f"{vp['eer'] - cl['eer']:+.2f} pp"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="~/data/volto")
    ap.add_argument("--diag-dir", default="results/diag")
    ap.add_argument("--out", default="results/section5_data.md")
    args = ap.parse_args()

    methods = ["stage1", "volto_plus", "volto_star", "sn", "cuda",
               "volto_plus_v2", "volto_plus_v3",
               "volto_plus_v4", "volto_plus_v5", "volto_plus_v6"]
    lines = ["# 第 5 节「结果」配套数据（自动生成）", ""]

    # ---- Stage-1 保护效果 ----
    lines += ["## Stage-1 保护效果（逐条统计）", "",
              "PESQ / SNR 都是「受保护音频 vs **原始干净**音频」。论文 Table II 报的是均值。", "",
              "| 方法 | 样本数 | PESQ 均值 | PESQ 中位 | PESQ 最小 | PESQ>1.99 占比 | "
              "SNR 均值 (dB) | SNR 中位 (dB) | SNR 最小 (dB) | SNR>6 dB 占比 | "
              "触发段局部 SNR 均值 (dB) | 实际水印 SNR 均值 (dB) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in methods:
        s = stage1_stats(args.data_root, m)
        if not s:
            continue
        lines.append(
            f"| {m} | {s['n']} | {s['pesq_mean']:.3f} | {s['pesq_median']:.3f} | "
            f"{s['pesq_min']:.3f} | {s['pesq_rate_199']:.1f}% | "
            f"{s['snr_mean']:.2f} | {s['snr_median']:.2f} | {s['snr_min']:.2f} | "
            f"{s['snr_rate_6']:.1f}% | "
            f"{_f(s['snr_trigger_mean'])} | {_f(s['wm_snr_target_mean'])} |")
    lines += ["", "注：「触发段局部 SNR」对 stage1 / sn / cuda 没有水印含义"
              "（stage1 那一行是 Stage-1 残差在参考点上的局部 SNR，inf 表示该处无残差）；"
              "Volto+ / Volto* 一行的局部 SNR 为负（约 -11.5 / -12.8 dB），说明按"
              "**整条音频 7.91 dB** 标定时，0.1 s 触发段里的噪声比该处语音还响约 11~13 dB"
              "（这正是  变体要检验的口径问题）。"]

    # ---- Stage-1 保护强度（缓存日志全量）----
    cs = stage1_cache_stats(args.data_root)
    if cs:
        lines += ["", "### Stage-1 保护强度（Stage-1 缓存日志全量统计）", "",
                  "纵向裁剪 / ACO 的「相似度」是辅助模型对**同一说话人**的余弦相似度；"
                  "论文把 < 0.6 当作「已被误识别成别人」的目标区间。", "",
                  "| 样本数 | 纵向相似度均值 | 纵向<0.6 | ACO 后相似度均值 | ACO 后<0.6 | "
                  "ACO 后 5% 分位 | 平均移除频带数 | ACO 兜底比例 | PESQ 均值 | PESQ>1.99 | "
                  "SNR 均值 | SNR>6dB |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        lines.append(
            f"| {cs['n']} | {cs['long_sim_mean']:.3f} | {cs['long_sim_rate_06']:.1f}% | "
            f"{cs['aco_sim_mean']:.3f} | {cs['aco_sim_rate_06']:.1f}% | {cs['aco_sim_p05']:.3f} | "
            f"{cs['n_aco_bins_mean']:.1f} | {cs['fallback_rate']:.1f}% | "
            f"{cs['pesq_mean']:.3f} | {cs['pesq_rate_199']:.1f}% | "
            f"{cs['snr_mean']:.2f} | {cs['snr_rate_6']:.1f}% |")

    # ---- 生成耗时（论文 Table IV） ----
    lines += ["", "## 生成耗时（论文 Table IV 口径：特征移除 + 水印嵌入）", "",
              "本机：WSL2，4 vCPU + 1 张 8 GB 显卡。「Stage-1 未命中缓存」一列取自 Stage-1 "
              "缓存日志里逐条的真实耗时（网格搜索 + ACO + PESQ 判据），是**单条冷启动**成本；"
              "「命中缓存」时 Stage-1 只需 ~2 ms/条。", "",
              "| 方法 | 样本数 | Stage-1 总耗时 (s) | Stage-2 总耗时 (s) | 生成总耗时 (s) | "
              "每样本 (s) | 墙钟每样本 (s) |", "|---|---|---|---|---|---|---|"]
    for m in methods:
        t = timing_stats(args.data_root, m)
        if not t:
            continue
        lines.append(f"| {m} | {t.get('n')} | {t.get('stage1_s', 0):.1f} | "
                     f"{t.get('stage2_s', 0):.1f} | {t.get('generation_s', 0):.1f} | "
                     f"{t.get('per_example_s', 0):.3f} | {t.get('per_example_wall_s', 0):.3f} |")

    # Stage-1 冷启动单条耗时（缓存日志里的 elapsed）
    cold = _stage1_cold_seconds(args.data_root)
    if cold is not None:
        lines += ["", f"- Stage-1 **并发缓存日志**估计的单条耗时：均值 {cold['mean']:.2f} s / "
                      f"中位数 {cold['median']:.2f} s（n={cold['n']}）。这批日志是 4 个分片并发"
                      "跑出来的（4 vCPU 争抢 + 长间隔），比单进程串行（~1.39 s/条）虚高约 8 倍；"
                      "Table IV 用 N=30 的受控基准。",
                  f"- Stage-1 **命中缓存**单条耗时：~0.002 s",
                  "- Table IV 口径的单进程串行基准（N = 30）见 `results/table4_vox.md`："
                  "Stage-1 only 1.389 s、Volto+ 1.896 s、Volto* 1.509 s、SN 0.095、CUDA 0.097 s/条",
                  "", "论文 Table IV（Vox 列）给的 Volto+ 生成耗时是 **17.12 s**、Volto* 是 **18.61 s**；"
                      "按单条口径对齐；论文的 Table IV 是单条耗时"
                      "。"]

    # ---- 压缩 / 降采样 / 量化消融（论文 Table VII 的近似）----
    comp = _compression_stats(ROOT / "results")
    if comp:
        lines += ["", "## 压缩消融（论文 Table VII 的近似：重训后保护是否还在）", "",
                  "对同一份数据做 8 kHz 降采样 / MP3 128 kbps / 8 bit 量化后再训练，"
                  "评测仍在**干净**测试集上做（`acc_cls` 与主表同口径）。",
                  "`clean` 行是「压缩后的干净数据」训练的对照，`volto_plus` 行是"
                  "「压缩后的受保护数据」；两行之差才是保护效果在压缩后残存多少。", "",
                  "| 条件 | 训练数据 | EER (%) | ACC 闭集 (%) | ACC 开集 (%) |",
                  "|---|---|---|---|---|"]
        for cond in ("downsample8000", "mp3128", "quantize8"):
            for src in ("clean", "volto_plus"):
                d = comp.get((cond, src))
                if not d:
                    continue
                cls = d.get("acc_cls")
                cls_s = f"{cls:.2f}" if isinstance(cls, (int, float)) and cls == cls else "-"
                lines.append(f"| {cond} | {src} | {d['eer']:.2f} | {cls_s} | {d['acc']:.2f} |")
        lines += ["", "| 条件 | ΔEER (volto_plus − clean, pp) | ΔACC 闭集 (volto_plus − clean, pp) |",
                  "|---|---|---|"]
        for cond in ("downsample8000", "mp3128", "quantize8"):
            a, b = comp.get((cond, "clean")), comp.get((cond, "volto_plus"))
            if not (a and b):
                continue
            e = b["eer"] - a["eer"]
            if a.get("acc_cls") is not None and b.get("acc_cls") is not None:
                c = b["acc_cls"] - a["acc_cls"]
                c_s = f"{c:+.2f}"
            else:
                c_s = f"{b['acc'] - a['acc']:+.2f}（1-NN）"
            lines.append(f"| {cond} | {e:+.2f} | {c_s} |")
        lines += ["", "对照：**不压缩**时 volto_plus − clean 的 ΔEER = "
                  f"{_delta_uncompressed(ROOT / 'results')}，ACC 闭集 Δ = "
                  f"{_delta_uncompressed(ROOT / 'results', key='acc_cls')}。"]

        # 匹配测试条件（测试集也过同样的压缩）——这才是能回答「保护还在不在」的口径
        tc = _compression_testcond_stats(ROOT / "results")
        if tc:
            lines += ["", "### 匹配测试条件（测试集也做同样的压缩）", "",
                      "上面的表有个设计缺陷：压缩后的训练集配**干净**测试集，六个模型的闭集 ACC "
                      "全部掉到随机水平（50 类 ≈ 2%），分不出保护还在不在。这里把测试集也过一遍"
                      "同样的压缩，用同一批 checkpoint 重评。", "",
                      "| 条件 | 训练数据 | EER (%) | ACC 闭集 (%) | ACC 开集 (%) |",
                      "|---|---|---|---|---|"]
            for cond in ("downsample8000", "mp3128", "quantize8"):
                for src in ("clean", "volto_plus"):
                    d = tc.get((cond, src))
                    if not d:
                        continue
                    cls = d.get("acc_cls")
                    cls_s = f"{cls:.2f}" if isinstance(cls, (int, float)) and cls == cls else "-"
                    lines.append(f"| {cond} | {src} | {d['eer']:.2f} | {cls_s} | {d['acc']:.2f} |")
            lines += ["", "| 条件 | ΔEER (volto_plus − clean, pp) | ΔACC 闭集 (pp) |",
                      "|---|---|---|"]
            for cond in ("downsample8000", "mp3128", "quantize8"):
                a, b = tc.get((cond, "clean")), tc.get((cond, "volto_plus"))
                if not (a and b):
                    continue
                e = b["eer"] - a["eer"]
                if a.get("acc_cls") is not None and b.get("acc_cls") is not None:
                    c_s = f"{b['acc_cls'] - a['acc_cls']:+.2f}"
                else:
                    c_s = f"{b['acc'] - a['acc']:+.2f}（1-NN）"
                lines.append(f"| {cond} | {e:+.2f} | {c_s} |")


    # ---- 水印绑定诊断 ----
    ddir = ROOT / args.diag_dir
    if ddir.exists():
        lines += ["", "## 水印绑定诊断（模型学没学到「水印 → 说话人」）", "",
                  "「WM 误接受」= 冒充查询 + 注册说话人的水印后，被 FAR=1% 阈值接受的比例"
                  "（对应论文 Table III 的 WM 列）；「Δcos」= 加水印后与注册说话人的余弦变化。",
                  "",
                  "| 模型 | 查询数 | CA 误接受 (%) | WM 误接受 (%) | Δcos→目标 | Δcos→本人 | "
                  "argmax 改变率 (%) | argmax 翻到目标 (%) |", "|---|---|---|---|---|---|---|---|"]
        # 只收「正式口径」的四个格子：<模型>_<方法>_closed_protEnroll.json。
        # results/diag 里还有 _s1（查询基底改为 Stage-1 输出，即完整两阶段）、
        # _startcrop（取前 3 秒）、v2/v3（旧生成器）等变体，它们口径不同，
        # 混进主表会误导。
        for p in sorted(ddir.glob("*.json")):
            if not _CANON_DIAG_RE.match(p.name):
                continue
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if "mean_d_cos_to_target" not in d:
                continue
            lines.append(
                f"| {p.stem} | {d.get('n_queries')} | {d.get('ca_false_accept', float('nan')):.2f} | "
                f"{d.get('wm_false_accept', float('nan')):.2f} | "
                f"{d.get('mean_d_cos_to_target', float('nan')):+.4f} | "
                f"{d.get('mean_d_cos_to_own', float('nan')):+.4f} | "
                f"{d.get('argmax_changed_rate', float('nan')):.1f} | "
                f"{d.get('flip_to_target_rate', float('nan')):.1f} |")
        lines += ["", "注：只列 `*_closed_protEnroll.json` 四个正式格子；"
                      "`_s1`（查询基底改为 Stage-1 输出，即完整两阶段）、"
                      "`_startcrop`（评测取前 3 秒）等口径变体见 。"]

        #  口径变体：单独一张小表，避免与正式四格混淆。
        var_rows = []
        for p in sorted(ddir.glob("*_closed_protEnroll.json")):
            if not _VARIANT_DIAG_RE.match(p.name):
                continue
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if "mean_d_cos_to_target" not in d:
                continue
            var_rows.append(
                f"| {p.stem} | {d.get('n_queries')} | {d.get('ca_false_accept', float('nan')):.2f} | "
                f"{d.get('wm_false_accept', float('nan')):.2f} | "
                f"{d.get('mean_d_cos_to_target', float('nan')):+.4f} | "
                f"{d.get('mean_d_cos_to_own', float('nan')):+.4f} | "
                f"{d.get('flip_to_target_rate', float('nan')):.1f} | "
                f"{d.get('threshold', float('nan')):.4f} |")
        if var_rows:
            lines += ["", "### 口径变体（ 图案颜色 /  幅度搜索）", "",
                      "与主表同协议（受保护注册、FAR=1% 校准、锚定裁剪），只改生成口径。"
                      "每行用自己的 CMVN 特征库校准，**阈值不可跨行直接比**；"
                      "Δcos 与阈值无关，跨行可比。解读见 。", "",
                      "| 变体 | 查询数 | CA (%) | WM (%) | Δcos→目标 | Δcos→本人 | "
                      "argmax 翻到目标 (%) | 阈值 |", "|---|---|---|---|---|---|---|---|"]
            lines += var_rows

    # ---- 数据集规模 ----
    lines += ["", "## 受保护数据集规模", "", "| 方法 | 样本数 | 说话人 | 备注 |", "|---|---|---|---|"]
    for m, dn in DATA_DIRS.items():
        d = Path(args.data_root).expanduser() / dn
        mf = d / "manifest.jsonl"
        if not mf.exists():
            continue
        rows = _jsonl(mf)
        spk = len({r.get("speaker") for r in rows})
        lines.append(f"| {m} | {len(rows)} | {spk} | {dn} |")

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n[done] -> {out}")


if __name__ == "__main__":
    main()
