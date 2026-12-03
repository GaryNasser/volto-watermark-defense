"""论文 Table VIII：Vox 上不同保护比例（0.1–0.9）的 TDNN 训练/评测。

流程（每个比例、每种方法）：
    clean + protected 按比例混合 -> 新训练集 -> 训练 TDNN -> 干净测试集评测
rate = 0 用 Table II 的 clean 结果，rate = 1 用完整受保护数据集的结果。

用法：
    python -m volto.scripts.run_rate_ablation --methods volto_plus volto_star \
        --ratios 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 --suffix _vox
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def sh(cmd, log_file):
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    print(f"$ {cmd}", flush=True)
    r = subprocess.run(f"{cmd} > {log_file} 2>&1", shell=True, cwd=str(ROOT))
    if r.returncode != 0:
        print(f"!! 失败（{r.returncode}）：{cmd}", flush=True)
        try:
            tail = Path(log_file).read_text(encoding="utf-8", errors="replace").splitlines()[-20:]
            print("\n".join(tail), flush=True)
        except OSError:
            pass
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=["volto_plus", "volto_star"])
    ap.add_argument("--ratios", nargs="+", type=float,
                    default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    ap.add_argument("--model", default="tdnn")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--data-root", default="~/data/volto")
    ap.add_argument("--feat-root", default="~/data/volto/features")
    ap.add_argument("--run-root", default="~/data/volto/runs")
    ap.add_argument("--results", default="results/full")
    ap.add_argument("--suffix", default="_vox")
    args = ap.parse_args()

    data_root = Path(args.data_root).expanduser()
    feat_root = Path(args.feat_root).expanduser()
    run_root = Path(args.run_root).expanduser()
    results = ROOT / args.results
    results.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    clean_data = data_root / "VoxCeleb1"
    clean_feat = feat_root / "VoxCeleb1_clean"

    for method in args.methods:
        prot_dir = data_root / f"VoxCeleb1_{method}"
        for ratio in args.ratios:
            rr = int(round(ratio * 100))
            mix_dir = data_root / f"VoxCeleb1_{method}_mix{rr}"
            feat_dir = feat_root / mix_dir.name
            tag = f"{args.model}_{method}_rate{rr}{args.suffix}"
            res_path = results / f"{tag}.json"
            if res_path.exists():
                print(f"[skip] {tag} 已有结果")
                continue
            if not (mix_dir / "manifest.jsonl").exists():
                if not sh(f"{py} -m volto.scripts.make_mixed_dataset "
                          f"--clean-dir {clean_data} --protected-dir {prot_dir} "
                          f"--out-dir {mix_dir} --ratio {ratio}", f"/tmp/mix_{tag}.log"):
                    continue
            if not (feat_dir / "index.json").exists():
                if not sh(f"{py} -m volto.scripts.precompute --data-dir {mix_dir} "
                          f"--feat-dir {feat_dir}", f"/tmp/feat_{tag}.log"):
                    continue
            run_dir = run_root / tag
            if not (run_dir / "TRAINED").exists():
                if not sh(f"{py} -m volto.train --model {args.model} "
                          f"--data-dir {mix_dir} --feat-dir {feat_dir} "
                          f"--test-data-dir {clean_data} --test-feat-dir {clean_feat} "
                          f"--out-dir {run_dir} --epochs {args.epochs} "
                          f"--batch-size {args.batch_size}", f"/tmp/trainlogs/{tag}.log"):
                    continue
            if not sh(f"{py} -m volto.scripts.eval_speaker --ckpt {run_dir / 'best.pt'} "
                      f"--data-dir {mix_dir} --feat-dir {feat_dir} "
                      f"--test-data-dir {clean_data} --test-feat-dir {clean_feat} "
                      f"--cmvn-feat-dir {feat_dir} --out {res_path} --tag {tag}",
                      f"/tmp/trainlogs/{tag}.eval.log"):
                continue
            d = json.loads(res_path.read_text(encoding="utf-8"))
            print(f"[done] {tag}: EER={d.get('eer'):.2f}%  "
                  f"ACC={d.get('acc_cls', float('nan')):.2f}%", flush=True)


if __name__ == "__main__":
    main()
