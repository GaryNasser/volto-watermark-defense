"""论文 Table IV 的全量计时基准（3 数据集 × 7 方法）。

口径与论文一致：只计「生成/施加」时间，不含离线预训练。
  * Stage-1 / Volto+ / Volto*：N=30 冷启动，每条都从原始音频重新走完整流程，
    不读 Stage-1 缓存（`make_protected --limit 30`，无 --stage1-cache）；
  * SN / CUDA / EMN / RUE / TUE：直接读受保护数据集生成时写的 timing.json
    （learn_s 是离线迭代，apply_s 是逐条施加）。

输出：/tmp/bench_full/<ds>_<method>.json，字段与 report_table4.py 对齐。

用法：
    python -m volto.scripts.bench_time_full --datasets vox cmu fsc
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DS = {"vox": "VoxCeleb1", "cmu": "CMU_Arctic", "fsc": "FluentSpeechCommands"}
SNR = {"vox": 7.91, "cmu": 15.60, "fsc": 12.29}
BASELINES = ["sn", "cuda", "emn", "rue", "tue"]
GEN = "~/data/volto/runs/volto_star_gen/last.pt"


def run(cmd, log):
    print("$", cmd, flush=True)
    with open(log, "w", encoding="utf-8") as fh:
        r = subprocess.run(cmd, shell=True, cwd=str(ROOT), stdout=fh, stderr=fh)
    if r.returncode != 0:
        tail = Path(log).read_text(encoding="utf-8", errors="replace").splitlines()[-15:]
        print("\n".join(tail), flush=True)
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["vox", "cmu", "fsc"])
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--data-root", default="~/data/volto")
    ap.add_argument("--feat-root", default="~/data/volto/features")
    ap.add_argument("--out-root", default="/tmp/bench_full")
    args = ap.parse_args()

    data_root = Path(args.data_root).expanduser()
    feat_root = Path(args.feat_root).expanduser()
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    py = sys.executable

    for ds in args.datasets:
        name = DS[ds]
        ds_out = out_root / ds
        ds_out.mkdir(parents=True, exist_ok=True)
        data = data_root / name
        feat = feat_root / f"{name}_clean"
        sur = data_root / f"runs/lstm_sv_{name}_clean/best.pt"
        for method in ["stage1", "volto_plus", "volto_star"]:
            if method == "stage1":
                mflag = "none"
                extra = ""
            elif method == "volto_plus":
                mflag = "volto_plus"
                extra = f"--wm-snr-db {SNR[ds]}"
            else:
                mflag = "volto_star"
                extra = (f"--wm-snr-db {SNR[ds]} "
                         f"--volto-star-ckpt {Path(GEN).expanduser()}")
            outdir = Path("/tmp") / f"bench_{ds}_{method}"
            log = f"/tmp/bench_{ds}_{method}.log"
            cmd = (f"{py} -m volto.scripts.make_protected --method {mflag} "
                   f"--split train --limit {args.n} --data-dir {data} "
                   f"--out-dir {outdir} --surrogate-ckpt {sur} "
                   f"--cmvn-feat-dir {feat} {extra}")
            if not run(cmd, log):
                continue
            tj = outdir / "timing.json"
            if not tj.exists():
                print(f"[warn] 没有 timing.json：{tj}")
                continue
            d = json.loads(tj.read_text(encoding="utf-8"))
            rec = {"method": method, "n": args.n,
                   "per_example_s": d.get("per_example_s", 0.0),
                   "per_example_wall_s": d.get("per_example_s", 0.0),
                   "learn_s": 0.0,
                   "stage1_s": d.get("stage1_s", 0.0),
                   "stage2_s": d.get("stage2_s", 0.0)}
            (ds_out / f"{method}.json").write_text(
                json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        for method in BASELINES:
            src = data_root / f"{name}_{method}" / "timing.json"
            if not src.exists():
                print(f"[skip] {src} 不存在")
                continue
            d = json.loads(src.read_text(encoding="utf-8"))
            rec = {"method": method, "n": d.get("n", 0),
                   "per_example_s": d.get("per_example_s", 0.0),
                   "per_example_wall_s": d.get("per_example_wall_s", 0.0),
                   "learn_s": d.get("learn_s", 0.0)}
            (ds_out / f"{method}.json").write_text(
                json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[done] {ds}")


if __name__ == "__main__":
    main()
