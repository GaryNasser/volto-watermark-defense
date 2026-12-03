"""汇总 Table VI（预训练模型在 CMU/FSC 上的识别准确率）。

输入：results/full/table6_<ds>.json（eval_table6.py 产物）。
"""

import argparse
import json
from pathlib import Path

from .paper_reference import TABLE_VI

ROOT = Path(__file__).resolve().parents[2]
DS = {"cmu": "CMU", "fsc": "FSC"}
PAPER_MODEL = {"resnetse": 0, "eres2net": 1, "campplus": 2}
METHODS = ["clean", "cuda", "sn", "emn", "rue", "tue", "wavefuzz",
           "volto_plus", "volto_star"]
LABEL = {"clean": "Clean", "cuda": "CUDA", "sn": "SN", "emn": "EMN",
         "rue": "RUE", "tue": "TUE", "wavefuzz": "WaveFuzz",
         "volto_plus": "Volto+", "volto_star": "Volto*"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/full")
    ap.add_argument("--out", default="results/full/table6.md")
    args = ap.parse_args()
    root = ROOT / args.results

    lines = ["# Table VI：预训练 SR 模型在 CMU / FSC 上的识别准确率 (%)", "",
             "训练：clean Vox（Table II 的 ResNetSE / ERes2Net / CAM++ checkpoint）；"
             "注册：每说话人一半干净样本；查询：对应另一半的 clean / 受保护版本；"
             "指标：余弦 1-NN 说话人识别准确率。", ""]
    for ds, name in DS.items():
        p = root / f"table6_{ds}.json"
        if not p.exists():
            lines += [f"## {name}", "", "（尚无结果）", ""]
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        models = list(d)
        lines += [f"## {name}", "",
                  "| 方法 | " + " | ".join(models) + " |",
                  "|---|" + "---|" * len(models)]
        for m in METHODS:
            vals = [d.get(mo, {}).get(m, {}).get("acc") for mo in models]
            if all(v is None for v in vals):
                continue
            lines.append("| " + LABEL[m] + " | " +
                         " | ".join(f"{v:.2f}" if v is not None else "-" for v in vals) +
                         " |")
        lines.append("")

        ref = TABLE_VI.get(name, {})
        if ref:
            lines += ["论文 Table VI（同一数据集）：", "",
                      "| 方法 | ResNetSE | ERes2Net | CAM++ |", "|---|---|---|---|"]
            for m in METHODS:
                key = {"clean": "Clean", "cuda": "CUDA", "sn": "SN", "emn": "EMN",
                       "rue": "RUE", "tue": "TUE", "volto_plus": "Volto+",
                       "volto_star": "Volto*"}.get(m)
                v = ref.get(key) if key else None
                if v:
                    lines.append(f"| {LABEL[m]} | {v[0]:.3f} | {v[1]:.3f} | {v[2]:.3f} |")
            lines.append("")

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n[done] -> {out}")


if __name__ == "__main__":
    main()
