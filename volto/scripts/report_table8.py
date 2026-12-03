"""生成论文 Table VIII 的对照表（不同保护比例下的 EER / ACC）。

论文 Table VIII（Vox，Volto+ / Volto* 在 rate = 0 ~ 1.0 下的 EER / ACC）。
跑了 rate = 0 / 0.1 / 0.2 / 0.4 / 1.0 五个点（TDNN，Volto+）：
  * rate 0.0 -> results/tdnn_clean_closed.json
  * rate 0.1 -> results/tdnn_volto_plus_rate10.json
  * rate 0.2 -> results/tdnn_volto_plus_rate20.json
  * rate 0.4 -> results/tdnn_volto_plus_rate40.json
  * rate 1.0 -> results/tdnn_volto_plus_closed.json

用法：
    python -m volto.scripts.report_table8 --out results/table8_vox.md
"""

import argparse
import json
from pathlib import Path

from .paper_reference import TABLE_VIII

ROOT = Path(__file__).resolve().parents[2]

DS = {"vox": "VoxCeleb1", "cmu": "CMU_Arctic", "fsc": "FluentSpeechCommands"}


def files_for(method, results_dir, suffix):
    name = DS.get(suffix.strip("_"), "VoxCeleb1")
    out = {0.0: ROOT / results_dir / f"tdnn_clean{suffix}.json",
           1.0: ROOT / results_dir / f"tdnn_{method}{suffix}.json"}
    for rr in range(10, 100, 10):
        out[rr / 100.0] = ROOT / results_dir / f"tdnn_{method}_rate{rr}{suffix}.json"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/table8_vox.md")
    ap.add_argument("--method", default="volto_plus", choices=["volto_plus", "volto_star"])
    ap.add_argument("--results-dir", default="results/full")
    ap.add_argument("--suffix", default="_vox")
    args = ap.parse_args()

    ours = {}
    for ratio, p in files_for(args.method, args.results_dir, args.suffix).items():
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        ours[ratio] = d

    label = "Volto+" if args.method == "volto_plus" else "Volto*"
    lines = [f"# Table VIII：不同保护比例下的模型性能（Vox / TDNN / {label}）", "",
             "| 保护比例 | 本实现 EER (%) | 本实现 ACC 1-NN (%) | 本实现 ACC 闭集 (%) | "
             "论文 Volto+ EER (%) | 论文 Volto+ ACC (%) | ΔEER vs rate 0 (pp) | "
             "ΔACC 闭集 vs rate 0 (pp) | ΔACC 1-NN vs rate 0 (pp) |",
             "|---|---|---|---|---|---|---|---|---|"]
    base = ours.get(0.0)
    for ratio in sorted(ours):
        d = ours[ratio]
        pv = TABLE_VIII.get(label, {}).get(round(ratio, 2))
        d_eer = (d.get("eer") - base["eer"]) if base else float("nan")
        # 论文 Table VIII 的 ACC 是闭集分类头，差值也按闭集算（1-NN 只作参考单列）
        d_acc = (d.get("acc_cls") - base["acc_cls"]) if base else float("nan")
        d_acc1 = (d.get("acc") - base["acc"]) if base else float("nan")
        lines.append(
            f"| {ratio:.1f} | {d.get('eer', float('nan')):.2f} | "
            f"{d.get('acc', float('nan')):.2f} | {d.get('acc_cls', float('nan')):.2f} | "
            f"{pv[0] if pv else float('nan'):.2f} | {pv[1] if pv else float('nan'):.2f} | "
            f"{d_eer:+.2f} | {d_acc:+.2f} | {d_acc1:+.2f} |")

    ref = TABLE_VIII.get(label, {})
    lines += ["", f"论文 Table VIII 的原始数值（{label}，Vox）：", "",
              "| 保护比例 | " + " | ".join(f"{r}" for r in sorted(ref)) + " |",
              "|---|" + "---|" * len(ref),
              "| EER (%) | " + " | ".join(f"{ref[r][0]:.2f}"
                                        for r in sorted(ref)) + " |",
              "| ACC (%) | " + " | ".join(f"{ref[r][1]:.2f}"
                                        for r in sorted(ref)) + " |", "",
              "论文的观察：保护比例整体越高、性能越差；rate = 0.1 的下降比 0.2 更明显"
              "（论文归因于模型先过拟合少量不可学习样本）。这里的 clean 基线 EER/ACC "
              "与论文不同（测试集协议不同），因此只看**趋势**，不直接比数值。"]

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n[done] -> {out}")


if __name__ == "__main__":
    main()
