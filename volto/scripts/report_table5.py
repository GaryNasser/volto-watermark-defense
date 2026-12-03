"""汇总 WV-MOS / UTMOS 预测结果，生成论文 Table V 风格的对照表。

输入：results/full/mos_<ds>_<method>_<predictor>.json（eval_mos.py 产物）。
"""

import argparse
import json
from pathlib import Path

from .paper_reference import TABLE_V

ROOT = Path(__file__).resolve().parents[2]
DS = {"vox": "Vox", "cmu": "CMU", "fsc": "FSC"}
PAPER_NAME = {"clean": "Clean", "cuda": "CUDA", "sn": "SN", "emn": "EMN",
              "rue": "RUE", "tue": "TUE", "wavefuzz": "WaveFuzz",
              "volto_plus": "Volto+", "volto_star": "Volto*"}
METHODS = ["clean", "cuda", "sn", "emn", "rue", "tue", "wavefuzz",
           "volto_plus", "volto_star"]
LABEL = {"clean": "Clean", "cuda": "CUDA", "sn": "SN", "emn": "EMN",
         "rue": "RUE", "tue": "TUE", "wavefuzz": "WaveFuzz",
         "volto_plus": "Volto+", "volto_star": "Volto*"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/full")
    ap.add_argument("--out", default="results/full/table5.md")
    args = ap.parse_args()
    root = ROOT / args.results

    data = {}
    for ds in DS:
        for m in METHODS:
            for pred in ("wvmos", "utmos"):
                p = root / f"mos_{ds}_{m}_{pred}.json"
                if p.exists():
                    data[(ds, m, pred)] = json.loads(p.read_text(encoding="utf-8"))

    lines = ["# Table V：WV-MOS / UT-MOS 预测感知质量", "",
             "数值为 500 条随机样本的预测 MOS 均值（越大越好）；"
             "论文 Table V 的绝对值取决于预测器版本，这里主要看方法间排序。", ""]
    for ds, name in DS.items():
        lines += [f"## {name}", "",
                  "| 方法 | WV-MOS | UT-MOS | ΔWV vs clean | ΔUT vs clean | 论文 WV/UT |",
                  "|---|---|---|---|---|---|"]
        base = {pred: data.get((ds, "clean", pred), {}).get("mean")
                for pred in ("wvmos", "utmos")}
        for m in METHODS:
            w = data.get((ds, m, "wvmos"), {}).get("mean")
            u = data.get((ds, m, "utmos"), {}).get("mean")
            dw = (w - base["wvmos"]) if (w is not None and base["wvmos"] is not None) else None
            du = (u - base["utmos"]) if (u is not None and base["utmos"] is not None) else None
            ref = TABLE_V.get(name, {}).get(PAPER_NAME[m])
            ref_s = f"{ref[0]:.2f} / {ref[1]:.2f}" if ref else "-"
            lines.append(
                f"| {LABEL[m]} | {w:.3f} | {u:.3f} | "
                f"{dw:+.3f} | {du:+.3f} | {ref_s} |" if w is not None and u is not None
                else f"| {LABEL[m]} | - | - | - | - | {ref_s} |")
        lines.append("")

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n[done] -> {out}")


if __name__ == "__main__":
    main()
