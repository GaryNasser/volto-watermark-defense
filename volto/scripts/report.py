"""汇总 results/*.json，生成论文风格的表格（Table II / III / IV 的本地子集）。"""

import argparse
import csv
import json
import re
from pathlib import Path

from .paper_reference import TABLE_II, PAPER_HEADLINE as PH

ROOT = Path(__file__).resolve().parents[2]

# 方法 -> 受保护数据集目录名（相对 data-root）
DATA_DIRS = {
    "clean": "VoxCeleb1",
    "stage1": "VoxCeleb1_stage1",
    "volto_plus": "VoxCeleb1_volto_plus",
    "volto_star": "VoxCeleb1_volto_star",
    "sn": "VoxCeleb1_sn",
    "cuda": "VoxCeleb1_cuda",
}

# Table II 的 Vox 列（EER%, ACC%）。
# Clean EER 的差异来自切分：这里用「视频不重叠」的 train/test，基线更干净。
# 数值统一从 paper_reference.py 取（那里有论文全部三个数据集、六种模型的原表）。
_METHOD_MAP = {"Clean": "clean", "CUDA": "cuda", "SN": "sn",
               "EMN": "emn", "RUE": "rue", "TUE": "tue",
               "WaveFuzz": "wavefuzz",
               "Volto+": "volto_plus", "Volto*": "volto_star"}

DS_LABEL = {"vox": "Vox", "cmu": "CMU", "fsc": "FSC"}
DS_NAME = {"vox": "VoxCeleb1", "cmu": "CMU_Arctic",
           "fsc": "FluentSpeechCommands"}

# 论文 Table II 只比较这 6 种方法。消融变体（v4/v5/v6 的 2×2 图案×幅度实验、rate 消融、
# 随机裁剪对照）虽然也产出 results/*.json，但不能混进主表——
# 它们会把「ACC 最大下降 / EER 平均上升」这两个跨表汇总数字带偏。
_VARIANT_RE = re.compile(
    r"^(volto_plus_v\d+"                       #  的 2×2 图案×幅度变体
    r"|volto_plus_rate\d+"                     # Table VIII 的保护比例消融
    r"|.+_(downsample|mp3|quantize)\d+(_testcond)?)$")  # Table VII 的压缩/降采样/量化条件

PAPER_MODEL_ALIAS = {"campplus": "cam++"}


def paper_model(name):
    return PAPER_MODEL_ALIAS.get(name, name)


PAPER_VOX = {}
PAPER_VOX_QUALITY = {}
for _pname, _lname in _METHOD_MAP.items():
    _entry = TABLE_II["Vox"].get(_pname)
    if not _entry:
        continue
    for _model, _val in _entry[2].items():
        PAPER_VOX[(_lname, _model)] = _val
    if _entry[0] is not None:
        PAPER_VOX_QUALITY[_lname] = (_entry[0], _entry[1])


def load_results(results_dir, suffix=""):
    out = {}
    for p in sorted(results_dir.glob("*.json")):
        if suffix and not p.stem.endswith(suffix):
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if "eer" in d:
            out[p.stem] = d
    return out


def load_quality(data_root, method, dir_map=None):
    """从受保护数据集的 quality.jsonl 汇总 PESQ / SNR。"""
    mapping = dir_map if dir_map is not None else DATA_DIRS
    d = Path(data_root).expanduser() / mapping.get(method, method)
    p = d / "quality.jsonl"
    if not p.exists():
        return None
    pesq, snr = [], []
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        v = r.get("pesq_vs_orig")
        if v is not None and v == v:      # 过滤 nan
            pesq.append(float(v))
        v = r.get("snr_vs_orig")
        if v is not None and v == v:
            snr.append(float(v))
    if not pesq and not snr:
        return None
    out = {"pesq": sum(pesq) / len(pesq) if pesq else None,
           "pesq_min": min(pesq) if pesq else None,
           "snr": sum(snr) / len(snr) if snr else None,
           "snr_min": min(snr) if snr else None,
           "n": len(pesq)}
    # 触发段局部 SNR（参考口径）：论文 Table II 的 SNR 列是**整条音频**残差 SNR
    # （Volto+ 论文 7.96 dB，正文给的水印 SNR 是 7.91 dB），，
    # 那个窗口里的 SNR 没有意义，一律留空。
    pt = d / "quality_trigger.jsonl"
    if method in ("volto_plus", "volto_star") and pt.exists():
        ts = []
        for line in pt.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                v = json.loads(line).get("snr_trigger")
            except Exception:
                continue
            if v is not None and v == v and abs(v) < 1e6:
                ts.append(float(v))
        if ts:
            out["snr_trigger"] = sum(ts) / len(ts)
            out["snr_trigger_min"] = min(ts)
            out["snr_trigger_rate6"] = 100.0 * sum(1 for x in ts if x > 6) / len(ts)
    return out


def parse_tag(tag, suffix=""):
    """<model>_<method>[suffix] -> (model, method)"""
    if suffix and tag.endswith(suffix):
        tag = tag[: -len(suffix)]
    for m in ("tdnn", "ecapa", "resnetse", "res2net", "eres2net", "campplus",
              "lstm_sv"):
        if tag.startswith(m + "_"):
            return m, tag[len(m) + 1:]
    return tag, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/table2_vox.md")
    ap.add_argument("--suffix", default="", help="结果文件名的后缀（如 _closed）")
    ap.add_argument("--data-root", default="~/data/volto",
                    help="受保护数据集所在根目录（用于汇总 PESQ/SNR）")
    ap.add_argument("--keep-variants", action="store_true",
                    help="把 v4/v5/v6、rate 等消融变体也放进主表（默认排除）")
    ap.add_argument("--dataset", default="vox", choices=sorted(DS_LABEL),
                    help="数据集短名：vox / cmu / fsc")
    args = ap.parse_args()

    # 按数据集重绑全局表：论文原表、受保护目录名
    global PAPER_VOX, PAPER_VOX_QUALITY, DATA_DIRS
    label = DS_LABEL[args.dataset]
    name = DS_NAME[args.dataset]
    DATA_DIRS = {"clean": name}
    for _m in ("stage1", "volto_plus", "volto_star", "sn", "cuda",
               "emn", "rue", "tue", "wavefuzz"):
        DATA_DIRS[_m] = f"{name}_{_m}"
    PAPER_VOX = {}
    PAPER_VOX_QUALITY = {}
    for _pname, _lname in _METHOD_MAP.items():
        _entry = TABLE_II.get(label, {}).get(_pname)
        if not _entry:
            continue
        for _model, _val in _entry[2].items():
            PAPER_VOX[(_lname, _model)] = _val
        if _entry[0] is not None:
            PAPER_VOX_QUALITY[_lname] = (_entry[0], _entry[1])

    results_dir = (ROOT / args.results)
    res = load_results(results_dir, args.suffix)
    if not res:
        print(f"{results_dir} 里没有结果 json")
        return
    if not args.keep_variants:
        dropped = [t for t in res if _VARIANT_RE.match(parse_tag(t, args.suffix)[1])]
        for t in dropped:
            del res[t]
        if dropped:
            print(f"[note] 已排除消融变体（不参与 Table II 主表）：{', '.join(sorted(dropped))}")

    rows = {}
    for tag, d in res.items():
        model, method = parse_tag(tag, args.suffix)
        rows.setdefault(method, {})[model] = d

    models = sorted({m for v in rows.values() for m in v})
    methods = ["clean", "stage1", "sn", "cuda", "emn", "rue", "tue", "wavefuzz",
               "volto_plus", "volto_star"]
    methods = [m for m in methods if m in rows] + [m for m in rows if m not in methods]

    qual = {}
    for m in methods:
        q = load_quality(args.data_root, m, DATA_DIRS)
        if q:
            qual[m] = q

    lines = ["# Table II（本地子集）：方法 × 模型", "",
             "「ACC-闭集」是闭集分类头的 top-1（与论文 Table II 的 ACC 同口径）；"
             "「ACC-开集」是余弦最近邻的开集识别准确率（一般更高，仅作参考）。", "",
             "| 方法 | 模型 | EER (%) | ACC-闭集 (%) | ACC-开集 (%) | PESQ | SNR (dB) "
             "| 论文 Vox EER/ACC |",
             "|---|---|---|---|---|---|---|---|"]
    for method in methods:
        for model in models:
            d = rows[method].get(model)
            if d is None:
                continue
            q = qual.get(method)
            p_str = f"{q['pesq']:.2f}" if q and q["pesq"] is not None else "-"
            s_str = f"{q['snr']:.2f}" if q and q["snr"] is not None else "-"
            ref = PAPER_VOX.get((method, paper_model(model)))
            ref_str = f"{ref[0]:.2f} / {ref[1]:.2f}" if ref else "-"
            acc_cls = d.get("acc_cls")
            cls_str = f"{acc_cls:.2f}" if acc_cls is not None and acc_cls == acc_cls else "-"
            lines.append(f"| {method} | {model} | {d['eer']:.2f} | {cls_str} "
                         f"| {d['acc']:.2f} | {p_str} | {s_str} | {ref_str} |")

    # 相对 clean 的变化
    lines += ["", "# 相对 Clean 的退化（核心结论）", "",
              "ACC 一栏用闭集分类头（论文口径）。", "",
              "| 方法 | 模型 | ΔEER (pp) | ΔACC (pp) | 论文 Vox ΔEER/ΔACC |",
              "|---|---|---|---|---|"]
    deltas = []
    for method in methods:
        if method == "clean":
            continue
        for model in models:
            d = rows[method].get(model)
            c = rows.get("clean", {}).get(model)
            if d is None or c is None:
                continue
            de = d["eer"] - c["eer"]
            acc_d = d.get("acc_cls")
            acc_c = c.get("acc_cls")
            if acc_d is None or acc_c is None:
                acc_d, acc_c = d["acc"], c["acc"]
            da = acc_d - acc_c
            deltas.append((method, model, de, da))
            pm, pc = (PAPER_VOX.get((method, paper_model(model))),
                      PAPER_VOX.get(("clean", paper_model(model))))
            pref = (f"{pm[0] - pc[0]:+.2f} / {pm[1] - pc[1]:+.2f}"
                    if pm and pc else "-")
            lines.append(f"| {method} | {model} | {de:+.2f} | {da:+.2f} | {pref} |")

    # 与论文正文陈述的数字对比（论文：ACC 最大下降 21.44%，EER 平均上升 13.17%）
    if deltas:
        max_acc_drop = max(-da for _, _, _, da in deltas)
        avg_eer_rise = sum(de for _, _, de, _ in deltas) / len(deltas)
        lines += ["", "# 与论文正文数字对比", "",
                  "| 指标 | 论文 | 本实现（全部方法） |", "|---|---|---|",
                  f"| ACC 最大下降 (pp) | {PH['acc_max_drop_pp']} | {max_acc_drop:.2f} |",
                  f"| EER 平均上升 (pp) | {PH['eer_avg_rise_pp']} | {avg_eer_rise:.2f} |"]
        # 只统计「保护方法」（不含 SN / CUDA 这类噪声基线）
        prot = [d for d in deltas if d[0] in ("stage1", "volto_plus", "volto_star")]
        if prot:
            lines += ["", "只看保护方法（Stage-1 / Volto+ / Volto*，不含 SN、CUDA）：", "",
                      "| 指标 | 论文 | 本实现（保护方法） |", "|---|---|---|",
                      f"| ACC 最大下降 (pp) | {PH['acc_max_drop_pp']} | {max(-da for _, _, _, da in prot):.2f} |",
                      f"| EER 平均上升 (pp) | {PH['eer_avg_rise_pp']} | "
                      f"{sum(de for _, _, de, _ in prot) / len(prot):.2f} |"]
        # 论文正文那句 "Volto achieves a maximum reduction of 21.44% in model accuracy
        # and an increase of 13.17% in average EER" 里的 "Volto" 指的是论文的整体方法，
        # 但 Table II 里 Volto+（时域水印）与 Volto*（频域水印）是两行，
        # 所以这里再按变体分开给一遍，避免口径选择影响结论。
        for vname, vmethods in (("Volto+（时域水印）", ["volto_plus"]),
                                ("Volto*（频域水印）", ["volto_star"])):
            sub = [d for d in deltas if d[0] in vmethods]
            if not sub:
                continue
            lines += ["", f"只统计 {vname} 这一种变体：", "",
                      "| 指标 | 论文（Volto 整体） | 本实现 |", "|---|---|---|",
                      f"| ACC 最大下降 (pp) | {PH['acc_max_drop_pp']} | "
                      f"{max(-da for _, _, _, da in sub):.2f} |",
                      f"| EER 平均上升 (pp) | {PH['eer_avg_rise_pp']} | "
                      f"{sum(de for _, _, de, _ in sub) / len(sub):.2f} |"]
        # ACC 的两种口径都给一遍，避免结论依赖「ACC 用哪个定义」：
        #   acc_cls = 训练好的闭集分类头的 top-1；
        #   acc     = 测试集内余弦最近邻（1-NN）的说话人识别准确率。
        deltas_nn = []
        for method in methods:
            if method == "clean":
                continue
            for model in models:
                d = rows[method].get(model)
                c = rows.get("clean", {}).get(model)
                if d is None or c is None:
                    continue
                deltas_nn.append((method, model, d["eer"] - c["eer"], d["acc"] - c["acc"]))
        if deltas_nn:
            prot_nn = [x for x in deltas_nn if x[0] in ("stage1", "volto_plus", "volto_star")]
            nn_all_drop = max(-x[3] for x in deltas_nn)
            nn_all_eer = sum(x[2] for x in deltas_nn) / len(deltas_nn)
            nn_prot_drop = max(-x[3] for x in prot_nn) if prot_nn else float("nan")
            nn_prot_eer = (sum(x[2] for x in prot_nn) / len(prot_nn)
                           if prot_nn else float("nan"))
            lines += ["", "若 ACC 用「测试集内余弦 1-NN 说话人识别准确率」的口径：", "",
                      "| 指标 | 论文 | 本实现（全部方法） | 本实现（保护方法） |",
                      "|---|---|---|---|",
                      f"| ACC 最大下降 (pp) | {PH['acc_max_drop_pp']} | {nn_all_drop:.2f} | {nn_prot_drop:.2f} |",
                      f"| EER 平均上升 (pp) | {PH['eer_avg_rise_pp']} | {nn_all_eer:.2f} | {nn_prot_eer:.2f} |"]

    # 消融：单阶段（Stage-1 only）vs 完整两阶段
    # 论文里「单阶段 vs 完整」：只保留一个阶段时保护更弱 -> EER 更低、ACC 更高。
    # 因此完整 - 单阶段的差值应为 EER 上升、ACC 下降。
    abl_models = [m for m in ("tdnn", "ecapa") if m in rows.get("stage1", {})]
    if abl_models:
        lines += ["", "# 消融：完整两阶段 vs 单阶段（Stage-1 only）", "",
                  "| 模型 | 完整方法 | ΔEER (完整-单阶段, pp) | ΔACC (完整-单阶段, pp) |",
                  "|---|---|---|---|"]
        paper_abl = {"tdnn": (PH["ablation_eer_tdnn_pp"], PH["ablation_acc_tdnn_pp"]),
                     "ecapa": (PH["ablation_eer_ecapa_pp"], PH["ablation_acc_ecapa_pp"])}
        for m in abl_models:
            s = rows["stage1"][m]
            for full in ("volto_plus", "volto_star"):
                if full not in rows or m not in rows[full]:
                    continue
                f = rows[full][m]
                de = f["eer"] - s["eer"]
                acc_f, acc_s = f.get("acc_cls"), s.get("acc_cls")
                if acc_f is None or acc_s is None:
                    acc_f, acc_s = f["acc"], s["acc"]
                da = acc_f - acc_s
                lines.append(f"| {m} | {full} | {de:+.2f} | {da:+.2f} |")
        lines += ["", "论文中「单阶段 vs 完整」的差值（EER 下降 / ACC 上升）："
                  + "；".join(f"{m} {paper_abl[m][0]:.2f}% / {paper_abl[m][1]:.2f}%"
                              for m in abl_models)
                  + "（这里的对应差值取相反数：完整 - 单阶段）"]

    # 音频质量（论文 Table II 的 PESQ / SNR 列）
    if qual:
        lines += ["", "# 音频质量（受保护数据集 vs 原始音频）", "",
                  "「触发段 SNR」是与论文 Table II 的 SNR 列同口径的量"
                  "（论文 Volto+ 报 7.96 dB，正文给的水印 SNR 是 7.91 dB）；"
                  "「整条 SNR」是整条音频的残差信噪比，两者差别很大"
                  "（0.1 s 的触发段摊到整条音频上只占很小一部分能量）。", "",
                  "| 方法 | PESQ 均值 | PESQ 最小 | 整条 SNR 均值 (dB) | 触发段 SNR 均值 (dB) "
                  "| 触发段 >6 dB 占比 | 样本数 | 论文 Vox PESQ/SNR |",
                  "|---|---|---|---|---|---|---|---|"]
        for method in methods:
            q = qual.get(method)
            if not q:
                continue
            pq = PAPER_VOX_QUALITY.get(method)
            pq_str = f"{pq[0]:.2f} / {pq[1]:.2f}" if pq else "-"
            st = f"{q['snr_trigger']:.2f}" if q.get("snr_trigger") is not None else "-"
            r6 = (f"{q['snr_trigger_rate6']:.2f}%"
                  if q.get("snr_trigger_rate6") is not None else "-")
            lines.append(f"| {method} | {q['pesq']:.2f} | {q['pesq_min']:.2f} "
                         f"| {q['snr']:.2f} | {st} | {r6} | {q['n']} | {pq_str} |")
        # 论文的两条音质门槛：PESQ > 1.99 且 SNR > 6 dB
        lines += ["", "论文的音质门槛是 **PESQ > 1.99 且 SNR > 6 dB**；"
                  "Volto+ / Volto* 是论文中唯一同时满足这两个门槛的方法。"]
        for method in methods:
            q = qual.get(method)
            if not q or method == "clean":
                continue
            ok_p = q["pesq"] is not None and q["pesq"] > 1.99
            sw = q.get("snr")
            ok_s = sw is not None and sw > 6
            st = q.get("snr_trigger")
            extra = (f"；其中水印触发段（0.1 s）内 SNR 均值 {st:.2f} dB"
                     if st is not None else "")
            lines.append(f"- `{method}`：PESQ 均值 {q['pesq']:.2f} "
                         f"({'满足' if ok_p else '不满足'} > 1.99)，"
                         f"整条音频 SNR 均值 {sw:.2f} dB "
                         f"({'满足' if ok_s else '不满足'} > 6 dB){extra}")

    out = (ROOT / args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 同时出一份扁平 CSV（交付物：results/table2_vox.csv）
    csvp = out.with_suffix(".csv")
    with csvp.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "model", "eer", "acc_cls", "acc_open",
                    "d_eer_vs_clean", "d_acc_cls_vs_clean",
                    "pesq", "snr_whole", "snr_trigger",
                    "paper_eer", "paper_acc"])
        for method in methods:
            for model in models:
                d = rows[method].get(model)
                if d is None:
                    continue
                c = rows.get("clean", {}).get(model)
                de = da = ""
                if c is not None and method != "clean":
                    de = round(d["eer"] - c["eer"], 4)
                    ac, cc = d.get("acc_cls"), c.get("acc_cls")
                    if ac is None or cc is None:
                        ac, cc = d.get("acc"), c.get("acc")
                    if ac is not None and cc is not None:
                        da = round(ac - cc, 4)
                q = qual.get(method) or {}
                acc_cls = d.get("acc_cls")
                ref = PAPER_VOX.get((method, paper_model(model)))
                w.writerow([
                    method, model, round(d["eer"], 4),
                    round(acc_cls, 4) if acc_cls is not None else "",
                    round(d.get("acc", float("nan")), 4),
                    de, da,
                    round(q["pesq"], 4) if q.get("pesq") is not None else "",
                    round(q["snr"], 4) if q.get("snr") is not None else "",
                    round(q["snr_trigger"], 4) if q.get("snr_trigger") is not None else "",
                    ref[0] if ref else "", ref[1] if ref else "",
                ])

    print("\n".join(lines))
    print(f"\n[done] -> {out}  /  {csvp}")


if __name__ == "__main__":
    main()
