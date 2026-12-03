"""汇总生成耗时基准，生成论文 Table IV 风格的对照表。

论文 Table IV 报的是各方法的「平均生成时间」（每条样本的秒数）：
Volto（Stage-1 only）约 10 s/样本，SN / CUDA / Volto+ / Volto* 同表对比。

数据来源：/tmp/bench_time/<method>.json（由 wsl_bench_time.sh 产生，
每条样本都从**原始音频**重新走一遍完整流程，不复用 Stage-1 缓存）。

用法：
    python -m volto.scripts.report_table4 --bench-dir /tmp/bench_time \
        --out results/table4_vox.md
"""

import argparse
import csv
import json
from pathlib import Path

from .paper_reference import TABLE_IV

ROOT = Path(__file__).resolve().parents[2]

DS_LABEL = {"vox": "Vox", "cmu": "CMU", "fsc": "FSC"}

# 论文 Table IV 里没有 Stage-1-only 行；正文另说 "Volto achieves a total time
# of approximately 10 seconds per example"，按「Stage-1 only」对齐。
PAPER_STAGE1 = {"Vox": 10.0, "CMU": None, "FSC": None}

ORDER = ["stage1", "volto_plus", "volto_star", "sn", "cuda", "emn", "rue", "tue"]
LABEL = {
    "stage1": "Volto (Stage-1 only)",
    "volto_plus": "Volto+",
    "volto_star": "Volto*",
    "sn": "SN",
    "cuda": "CUDA",
    "emn": "EMN",
    "rue": "RUE",
    "tue": "TUE",
}
PAPER_KEY = {"volto_plus": "Volto+", "volto_star": "Volto*", "sn": "SN",
             "cuda": "CUDA", "emn": "EMN", "rue": "RUE", "tue": "TUE"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench-dir", default="/tmp/bench_time")
    ap.add_argument("--out", default="results/table4_vox.md")
    ap.add_argument("--csv", default="results/table4_vox.csv")
    ap.add_argument("--dataset", default="vox", choices=sorted(DS_LABEL))
    args = ap.parse_args()
    label = DS_LABEL[args.dataset]

    bdir = Path(args.bench_dir).expanduser()
    recs = {}
    for p in sorted(bdir.glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if "per_example_s" in d:
            recs[d.get("method", p.stem)] = d

    if not recs:
        print(f"{bdir} 里没有基准结果（先跑 wsl_bench_time.sh）")
        return
    # Stage-1-only 基准是用 `make_protected --method none` 跑的，
    # 落盘时 method 字段是 "none"，这里映射回 stage1 行。
    if "stage1" not in recs and "none" in recs:
        recs["stage1"] = dict(recs.pop("none"), method="stage1")

    methods = [m for m in ORDER if m in recs] + \
              [m for m in sorted(recs) if m not in ORDER]

    lines = ["# Table IV（本地子集）：平均生成时间", "",
             "口径严格按论文原文："
             "\"we only consider the time spent on the actual generation process, "
             "excluding any pre-training or offline preparation\"；"
             "SN / CUDA 只算「施加扰动」，Volto 只算「特征移除 + 水印嵌入」。"
             "音质评估（PESQ/SNR）属于测量开销，不计入。", "",
             "| 方法 | 样本数 | 生成时间 (s/样本) | 离线准备 (s) | 墙钟 (s/样本) | 论文 Vox (s/样本) |",
             "|---|---|---|---|---|---|"]
    rows = []
    for m in methods:
        d = recs[m]
        per = d["per_example_s"]
        if m == "stage1":
            ref = PAPER_STAGE1.get(label)
        else:
            ref = (TABLE_IV.get(PAPER_KEY.get(m, m), {}) or {}).get(
                label, (None, None))[1]
        ref_s = f"{ref:.2f}" if ref else "-"
        learn = d.get("learn_s")
        learn_s = f"{learn:.1f}" if learn is not None else "-"
        wall = d.get("per_example_wall_s")
        wall_s = f"{wall:.3f}" if wall is not None else "-"
        lines.append(f"| {LABEL.get(m, m)} | {d.get('n', '-')} | "
                     f"{per:.3f} | {learn_s} | {wall_s} | {ref_s} |")
        rows.append({"method": m, "label": LABEL.get(m, m),
                     "n": d.get("n", ""),
                     "per_example_s": round(per, 3),
                     "learn_s": round(learn, 2) if learn is not None else "",
                     "per_example_wall_s": round(wall, 3) if wall is not None else "",
                     "paper_per_example_s": ref if ref else ""})

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    csvp = ROOT / args.csv
    csvp.parent.mkdir(parents=True, exist_ok=True)
    with csvp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method", "label", "n",
                                           "per_example_s", "learn_s",
                                           "per_example_wall_s",
                                           "paper_per_example_s"])
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print("\n".join(lines))
    print(f"\n[done] -> {out}  /  {csvp}")


if __name__ == "__main__":
    main()
