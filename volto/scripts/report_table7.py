"""汇总 Table VII（压缩/降采样/量化后的 TDNN 性能）。

输入：results/full/tdnn_<src>_<cond>_fullvox.json
（由 run_compression_ablation.py --suffix _fullvox 产生）。
"""

import argparse
import json
from pathlib import Path

from .paper_reference import TABLE_VII

ROOT = Path(__file__).resolve().parents[2]
CONDS = [
    ("downsample", "8000"), ("downsample", "10000"), ("downsample", "12000"),
    ("mp3", "64"), ("mp3", "128"), ("mp3", "192"),
    ("quantize", "8"), ("quantize", "9"), ("quantize", "10"),
]
SRC = ["clean", "volto_plus", "volto_star"]
LABEL = {"clean": "Clean", "volto_plus": "Volto+", "volto_star": "Volto*"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/full")
    ap.add_argument("--out", default="results/full/table7.md")
    args = ap.parse_args()
    root = ROOT / args.results

    rows = {}
    for src in SRC:
        for mode, val in CONDS:
            name = f"tdnn_{src}_{mode}{val}_fullvox.json"
            p = root / name
            if p.exists():
                d = json.loads(p.read_text(encoding="utf-8"))
                rows.setdefault(src, {})[(mode, val)] = d

    lines = ["# Table VII：压缩 / 降采样 / 量化后的 TDNN 性能（Vox）", "",
             "每个条件：训练集先过一遍该处理，测试集保持干净；"
             "ACC 用闭集分类头。", "",
             "| 处理 | " + " | ".join(LABEL[s] for s in SRC) + " |",
             "|---|" + "---|" * len(SRC)]
    for mode, val in CONDS:
        cells = []
        for src in SRC:
            d = rows.get(src, {}).get((mode, val))
            if d is None:
                cells.append("-")
            else:
                cells.append(f"EER {d.get('eer', float('nan')):.2f} / "
                             f"ACC {d.get('acc_cls', float('nan')):.2f}")
        label = (f"downsample {val} Hz" if mode == "downsample" else
                 f"MP3 {val} kbps" if mode == "mp3" else f"quantize {val} bit")
        lines.append("| " + label + " | " + " | ".join(cells) + " |")
    lines.append("")

    lines += ["论文 Table VII（Vox）：", "",
              "| 处理 | Clean EER/ACC | Volto+ EER/ACC | Volto* EER/ACC |",
              "|---|---|---|---|"]
    for mode, val in [("none", "none")] + CONDS:
        key = (f"downsample{val}" if mode == "downsample" else
               f"mp3_{val}" if mode == "mp3" else
               f"quantize{val}" if mode == "quantize" else "none")
        cells = []
        for src in SRC:
            v = TABLE_VII.get(LABEL[src], {}).get(key)
            cells.append(f"{v[0]:.2f} / {v[1]:.2f}" if v else "-")
        label = ("None" if mode == "none" else
                 f"downsample {val} Hz" if mode == "downsample" else
                 f"MP3 {val} kbps" if mode == "mp3" else f"quantize {val} bit")
        lines.append("| " + label + " | " + " | ".join(cells) + " |")
    lines.append("")

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n[done] -> {out}")


if __name__ == "__main__":
    main()
