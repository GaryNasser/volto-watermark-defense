"""汇总「水印绑定」诊断结果（Table III 的机制层证据）。

读取 results/diag/*.json（volto.scripts.diagnose_watermark 的输出），
输出对照表：

  * 干净模型校准阈值（FAR=1%）口径下的冒充误接受率 CA / WM
  * 被测模型自校准阈值口径下的 CA / WM
  * 加水印后余弦到目标说话人的平均变化、argmax 翻转率

用法：
    python -m volto.scripts.report_watermark_binding --out results/watermark_binding.md
"""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# 结果文件 -> 表里的名字
LABELS = {
    "tdnn_volto_plus_closed.json": "TDNN / Volto+（注册=干净）",
    "ecapa_volto_plus_closed.json": "ECAPA / Volto+（注册=干净）",
    "tdnn_volto_plus_closed_protEnroll.json": "TDNN / Volto+（注册=受保护）",
    "ecapa_volto_plus_closed_protEnroll.json": "ECAPA / Volto+（注册=受保护）",
    "tdnn_volto_plus_closed_protEnroll_s1.json": "TDNN / Volto+（受保护注册+两阶段查询）",
    "ecapa_volto_plus_closed_protEnroll_s1.json": "ECAPA / Volto+（受保护注册+两阶段查询）",
    "tdnn_volto_star_closed.json": "TDNN / Volto*（注册=干净）",
    "ecapa_volto_star_closed.json": "ECAPA / Volto*（注册=干净）",
    "tdnn_volto_star_closed_protEnroll.json": "TDNN / Volto*（注册=受保护）",
    "ecapa_volto_star_closed_protEnroll.json": "ECAPA / Volto*（注册=受保护）",
    "tdnn_volto_star_closed_protEnroll_s1.json": "TDNN / Volto*（受保护注册+两阶段查询）",
    "ecapa_volto_star_closed_protEnroll_s1.json": "ECAPA / Volto*（受保护注册+两阶段查询）",
    "tdnn_volto_plus_v2_closed.json": "TDNN / Volto+ v2（窗口锚定位置）",
    "tdnn_volto_plus_v3_closed.json": "TDNN / Volto+ v3（窗口锚定 + 强触发）",
    "ecapa_volto_plus_v2_closed.json": "ECAPA / Volto+ v2（窗口锚定）",
    "ecapa_volto_plus_v3_closed.json": "ECAPA / Volto+ v3（窗口锚定 + 强触发）",
    "tdnn_volto_plus_v4_closed_protEnroll.json":
        "TDNN / Volto+ v4（有色高斯图案 + 档位幅度 + PESQ 参照原音频）",
    "tdnn_volto_plus_v5_closed_protEnroll.json":
        "TDNN / Volto+ v5（有色高斯图案 + 档位幅度，/）",
    "tdnn_volto_plus_v6_closed_protEnroll.json":
        "TDNN / Volto+ v6（白高斯图案 + 档位幅度， 的对照组）",
}

# 主口径的诊断文件名放在前面，其余按文件名排序
ORDER = [
    "tdnn_volto_plus_closed.json", "tdnn_volto_plus_closed_protEnroll.json",
    "tdnn_volto_plus_closed_protEnroll_s1.json",
    "ecapa_volto_plus_closed.json", "ecapa_volto_plus_closed_protEnroll.json",
    "ecapa_volto_plus_closed_protEnroll_s1.json",
    "tdnn_volto_star_closed.json", "tdnn_volto_star_closed_protEnroll.json",
    "tdnn_volto_star_closed_protEnroll_s1.json",
    "ecapa_volto_star_closed.json", "ecapa_volto_star_closed_protEnroll.json",
    "ecapa_volto_star_closed_protEnroll_s1.json",
    "tdnn_volto_plus_v2_closed.json", "ecapa_volto_plus_v2_closed.json",
    "tdnn_volto_plus_v3_closed.json", "ecapa_volto_plus_v3_closed.json",
    "tdnn_volto_plus_v4_closed_protEnroll.json",
    "tdnn_volto_plus_v5_closed_protEnroll.json",
    "tdnn_volto_plus_v6_closed_protEnroll.json",
]


def _is_binding_json(d):
    """只收「绑定诊断」的结果（排除评测结果、触发位置检查等）。"""
    return "ca_false_accept" in d or "mean_d_cos_to_target" in d


def _f(v, fmt="{:.2f}"):
    if v is None:
        return "-"
    try:
        return fmt.format(float(v))
    except (TypeError, ValueError):
        return "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--diag-dir", default="results/diag")
    ap.add_argument("--out", default="results/watermark_binding.md")
    args = ap.parse_args()

    diag_dir = ROOT / args.diag_dir
    rows = []
    seen = set()
    for name in ORDER:
        p = diag_dir / name
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        if not _is_binding_json(d):
            continue
        seen.add(name)
        rows.append((LABELS.get(name, name), d))
    # 诊断目录里其它绑定诊断结果也一并列出（防止漏掉）
    for p in sorted(diag_dir.glob("*.json")):
        if p.name in seen:
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            continue
        if not _is_binding_json(d):
            continue
        rows.append((LABELS.get(p.name, p.stem), d))

    lines = ["# 水印绑定诊断汇总（机制层证据）", "",
             "「CA」= 冒充查询（不含水印）被判为目标的误接受率；「WM」= 同样的冒充查询"
             "加上目标说话人的水印后的误接受率。若模型学到了「图案/位置 → 说话人」的绑定，"
             "WM 应显著高于 CA。",
             "",
             "**注册口径**决定 WM 列能不能实现出来：注册口径决定 WM 列："
             "两种都报——`base` = 注册说话人的**干净**音频，`protected` = 注册说话人的"
             "**受保护**音频（模型是在受保护数据上训练的，只有这种注册才对得上）。",
             "",
             "| 实验 | 注册 | 查询基 | 裁剪 | 触发幅度(均值) | CA(clean校准) | "
             "WM(clean校准) | WM/CA | CA(自校准) | WM(自校准) | WM/CA | "
             "Δcos→目标 | argmax改变率 | 翻转到目标率 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for label, d in rows:
        ca, wm = d.get("ca_false_accept"), d.get("wm_false_accept")
        cas, wms = d.get("ca_false_accept_self"), d.get("wm_false_accept_self")

        def ratio(a, b):
            try:
                if a is None or b is None or float(a) <= 0:
                    return "-"
                return f"{float(b) / float(a):.2f}x"
            except (TypeError, ValueError):
                return "-"

        lines.append(
            f"| {label} | {d.get('enroll_mode', '-')} | {d.get('query_base', '-')} | "
            f"{d.get('crop_anchor', '-')} | "
            f"{_f(d.get('wm_trigger_scale_mean'), '{:.4f}')} | "
            f"{_f(ca)} | {_f(wm)} | {ratio(ca, wm)} | "
            f"{_f(cas)} | {_f(wms)} | {ratio(cas, wms)} | "
            f"{_f(d.get('mean_d_cos_to_target'), '{:+.4f}')} | "
            f"{_f(d.get('argmax_changed_rate'))} | {_f(d.get('flip_to_target_rate'))} |")

    lines += ["", "论文 Table III（Vox）的对应口径：TDNN clean CA = 0.77、Volto+ CA = 2.68 / "
              "WM = 26.76；ECAPA clean CA = 2.05、Volto+ CA = 4.03 / WM = 16.76。"
              "论文里 WM/CA 比值在 4~7 倍之间，且 WM 列明显高于 BGM 列"
              "（TDNN：WM 26.76 vs BGM 9.20）。"]
    if not rows:
        lines += ["", "（暂无诊断结果）"]

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n[done] -> {out}")


if __name__ == "__main__":
    main()
