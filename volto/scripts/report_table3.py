"""汇总 results/verify/*.json，生成论文 Table III 风格的对照表。

论文 Table III（Vox 数据集）：

| 模型 | 训练数据 | CA | BGM | WM |
|---|---|---|---|---|
| TDNN | Clean | 0.77 | 3.47 | 3.43 |
| TDNN | Volto+ | 2.68 | 9.2 | 26.76 |
| TDNN | Volto* | 1.55 | 7.00 | 15.24 |
| E.TDNN(=ECAPA-TDNN) | Clean | 2.05 | 2.05 | 4.67 |
| E.TDNN | Volto+ | 4.03 | 7.00 | 16.76 |
| E.TDNN | Volto* | 3.04 | 7.43 | 14.59 |

口径，查询 = 另一个说话人的
音频（CA / +BGM / +注册说话人 i 的水印），报告**误接受率**。
"""

import argparse
import csv
import json
from pathlib import Path

from .paper_reference import TABLE_III

ROOT = Path(__file__).resolve().parents[2]

# 论文 Table III 的 Vox 列：(CA, BGM, WM)，数值统一取自 paper_reference.py
PAPER_VOX = {(model, train): tuple(vals)
             for model, d in TABLE_III["Vox"].items()
             for train, vals in d.items()}


def paper_model(name):
    return {"campplus": "cam++"}.get(name, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-dir", default="results/verify")
    ap.add_argument("--suffix", default="_closed")
    ap.add_argument("--out", default="results/table3_vox.md")
    ap.add_argument("--models", nargs="*", default=None,
                    help="只汇总这些模型（默认从结果文件自动推断）")
    args = ap.parse_args()

    vdir = ROOT / args.verify_dir
    res = {}
    for p in sorted(vdir.glob(f"*{args.suffix}.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        # 文件名格式：<model>__train<data>__thr<mode>_<suffix>.json
        stem = p.stem[: -len(args.suffix)]
        parts = stem.split("__")
        if len(parts) != 3:
            continue
        model, train, thr = parts
        train = train[len("train"):]
        thr = thr[len("thr"):]
        # 阈值口径后面可能跟 "_crop3"（锚定裁剪口径）
        crop = "整条音频"
        if "_crop" in thr:
            thr, c = thr.split("_crop", 1)
            crop = f"锚定 {c} s"
        res[(model, train, thr, crop)] = d
    if not res:
        print(f"{vdir} 里没有可用的验证结果")
        return

    lines = ["# Table III（本地子集）：水印验证准确率", "",
             "口径：查询 = **另一个说话人**的音频，三种变体 CA（干净）/ "
             "BGM（+随机背景音乐）/ WM（+注册说话人 i 的水印）；报告的是"
             "**误接受率**（false recognition）。"
             "阈值用该架构的 clean 训练模型按 FAR=1% 校准，"
             "整表共用。",
             "论文也没写**注册用什么音频**，所以下表把「注册=干净」与「注册=受保护」"
             "两种口径都列出来；WM 查询的水印幅度默认取受保护数据集里"
             "拟合出的**真实训练幅度**。",
             "下面按两种阈值口径分别给出整表；`far` 口径最接近论文。"]
    models = args.models or sorted({k[0] for k in res})
    for thr_mode in ("far", "eer"):
        if not any(k[2] == thr_mode for k in res):
            continue
        lines += ["", f"## 阈值口径：{thr_mode}", "",
                  "| 模型 | 训练数据 | 评测裁剪 | 注册口径 | CA | BGM | WM | WM−CA | WM/CA | 论文 Vox CA/BGM/WM |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for model in models:
            for train in ("clean", "volto_plus", "volto_star"):
                ref = PAPER_VOX.get((paper_model(model), train))
                ref_str = " / ".join(f"{x:.2f}" for x in ref) if ref else "-"
                for crop in ("整条音频", "锚定 3 s"):
                    d = res.get((model, train, thr_mode, crop))
                    if d is None:
                        continue
                    for pname, pdesc in (("B_paper_impostor", "注册=干净"),
                                         ("B_protected_enroll", "注册=受保护"),
                                         ("B_protected_enroll_pipeline_wm",
                                          "注册=受保护, WM=两阶段")):
                        b = d.get("protocols", {}).get(pname)
                        if not b:
                            continue
                        cells, gap, ratio = [], None, None
                        for k in ("ca", "bgm", "wm"):
                            v = b.get(k)
                            cells.append(f"{v['accept']:.2f}" if v else "-")
                        if b.get("ca") and b.get("wm"):
                            gap = b["wm"]["accept"] - b["ca"]["accept"]
                            if b["ca"]["accept"] > 0:
                                ratio = b["wm"]["accept"] / b["ca"]["accept"]
                        g = f"{gap:+.2f}" if gap is not None else "-"
                        r = f"{ratio:.2f}x" if ratio is not None else "-"
                        lines.append(f"| {model} | {train} | {crop} | {pdesc} | "
                                     + " | ".join(cells)
                                     + f" | {g} | {r} | {ref_str} |")

    # 辅助口径
    lines += ["", "## 其他注册/查询口径", "",
              "WM 查询是「完整两阶段流水线生成的 Volto 水印音频」、"
              "「查询被接受为注册说话人即验证成功」，但没写注册用什么音频、"
              "WM 查询是「干净音频+图案」还是「走完整流水线」。下面把四种组合都列出来：", "",
              "| 模型 | 训练数据 | 阈值口径 | 口径 | CA | BGM | WM |",
              "|---|---|---|---|---|---|---|"]
    proto_desc = {
        "B_paper_impostor": "注册=干净；WM=干净+图案",
        "B_protected_enroll": "注册=受保护；WM=干净+图案",
        "B_clean_enroll_pipeline_wm": "注册=干净；WM=完整两阶段流水线",
        "B_protected_enroll_pipeline_wm": "注册=受保护；WM=完整两阶段流水线（论文字面口径）",
    }
    for thr_mode in ("far", "eer"):
        for model in ("tdnn", "ecapa"):
            for train in ("clean", "volto_plus", "volto_star"):
                for crop in ("整条音频", "锚定 3 s"):
                    d = res.get((model, train, thr_mode, crop))
                    if d is None:
                        continue
                    pr = d.get("protocols", {})
                    for pname, desc in proto_desc.items():
                        b = pr.get(pname)
                        if not b:
                            continue
                        cells = []
                        for k in ("ca", "bgm", "wm"):
                            v = b.get(k)
                            cells.append(f"{v['accept']:.2f}" if v else "-")
                        lines.append(f"| {model} | {train} | {thr_mode}/{crop} | {desc} | "
                                     + " | ".join(cells) + " |")

    lines += ["", "## 辅助口径", "",
              "| 模型 | 训练数据 | 阈值口径 | A 同人接受 CA/BGM/WM | C 受保护注册 CA/BGM/WM |",
              "|---|---|---|---|---|"]
    for (model, train, thr, crop), d in sorted(res.items()):
        pr = d.get("protocols", {})
        a = pr.get("A_genuine", {})
        c = pr.get("C_protected_enroll", {})

        def cell(dd):
            return " / ".join(f"{dd[k]['accept']:.2f}" if dd.get(k) else "-"
                               for k in ("ca", "bgm", "wm"))
        lines.append(f"| {model} | {train} | {thr}/{crop} (thr={d.get('threshold'):.4f}) "
                     f"| {cell(a)} | {cell(c)} |")

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 扁平 CSV（交付物：results/table3_vox.csv）
    csvp = out.with_suffix(".csv")
    proto_desc_all = dict(proto_desc)
    proto_desc_all["A_genuine"] = "A 同人查询"
    proto_desc_all["C_protected_enroll"] = "C 受保护注册"
    with csvp.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "train_data", "threshold_mode", "threshold",
                    "crop", "protocol", "protocol_desc", "ca", "bgm", "wm",
                    "paper_ca", "paper_bgm", "paper_wm"])
        for (model, train, thr, crop), d in sorted(res.items()):
            ref = PAPER_VOX.get((paper_model(model), train))
            for pname, pr in d.get("protocols", {}).items():
                cells = []
                for k in ("ca", "bgm", "wm"):
                    v = pr.get(k)
                    cells.append(round(v["accept"], 4) if v else "")
                w.writerow([model, train, thr, round(d.get("threshold", float("nan")), 6),
                            crop, pname, proto_desc_all.get(pname, pname)] + cells
                           + (list(ref) if ref else ["", "", ""]))

    print("\n".join(lines))
    print(f"\n[done] -> {out}  /  {csvp}")


if __name__ == "__main__":
    main()
