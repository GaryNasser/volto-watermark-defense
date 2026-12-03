"""论文 Table VII 的实现：压缩/量化/降采样对保护效果的影响。

流程（每个条件）：
    受保护(或干净)训练集 --压缩--> 新训练集 --训练--> 用干净测试集评测
测试集不压缩：论文里被压缩的是「模型开发者拿到的训练数据」。

用法：
    python -m volto.scripts.run_compression_ablation \
        --sources clean volto_plus --conds downsample:8000 mp3:128 quantize:8 \
        --model tdnn --epochs 60
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

SRC_DIRS = {
    "clean": "VoxCeleb1",
    "volto_plus": "VoxCeleb1_volto_plus",
    "volto_star": "VoxCeleb1_volto_star",
}


def sh(cmd, log_file):
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    print(f"$ {cmd}", flush=True)
    r = subprocess.run(f"{cmd} > {log_file} 2>&1", shell=True, cwd=str(ROOT))
    if r.returncode != 0:
        print(f"!! 失败（{r.returncode}）：{cmd}", flush=True)
        tail = Path(log_file).read_text(encoding="utf-8", errors="replace").splitlines()[-20:]
        print("\n".join(tail), flush=True)
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", default=["clean", "volto_plus"])
    ap.add_argument("--conds", nargs="+", default=["downsample:8000", "mp3:128",
                                                  "quantize:8"])
    ap.add_argument("--model", default="tdnn")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--data-root", default="~/data/volto")
    ap.add_argument("--feat-root", default="~/data/volto/features")
    ap.add_argument("--run-root", default="~/data/volto/runs")
    ap.add_argument("--results", default="results")
    ap.add_argument("--suffix", default="_closed",
                    help="结果/运行目录后缀（全量实验用 _fullvox）")
    ap.add_argument("--split", default="train")
    args = ap.parse_args()

    data_root = Path(args.data_root).expanduser()
    feat_root = Path(args.feat_root).expanduser()
    run_root = Path(args.run_root).expanduser()
    results = ROOT / args.results
    results.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    clean_data = data_root / "VoxCeleb1"
    clean_feat = feat_root / "VoxCeleb1_clean"

    for src in args.sources:
        src_dir = data_root / SRC_DIRS[src]
        for cond in args.conds:
            mode, value = cond.split(":")
            name = f"{src}_{mode}{int(value)}"
            out_dir = data_root / f"{SRC_DIRS[src]}_{mode}{int(value)}"
            feat_dir = feat_root / out_dir.name
            tag = f"{args.model}_{name}{args.suffix}"
            res_path = results / f"{tag}.json"
            if res_path.exists():
                print(f"[skip] {tag} 已有结果")
                continue
            if not (out_dir / "manifest.jsonl").exists():
                if not sh(f"{py} -m volto.scripts.make_compressed_dataset "
                          f"--src-dir {src_dir} --out-dir {out_dir} "
                          f"--mode {mode} --value {value} --split {args.split}",
                          f"/tmp/compress_{name}.log"):
                    continue
            if not (feat_dir / "index.json").exists():
                if not sh(f"{py} -m volto.scripts.precompute --data-dir {out_dir} "
                          f"--feat-dir {feat_dir}", f"/tmp/feat_{name}.log"):
                    continue
            run_dir = run_root / tag
            if not (run_dir / "TRAINED").exists():
                if not sh(f"{py} -m volto.train --model {args.model} --data-dir {out_dir} "
                          f"--feat-dir {feat_dir} --test-data-dir {clean_data} "
                          f"--test-feat-dir {clean_feat} --out-dir {run_dir} "
                          f"--epochs {args.epochs} --batch-size {args.batch_size}",
                          f"/tmp/trainlogs/{tag}.log"):
                    continue
            if not sh(f"{py} -m volto.scripts.eval_speaker --ckpt {run_dir / 'best.pt'} "
                      f"--data-dir {out_dir} --feat-dir {feat_dir} "
                      f"--test-data-dir {clean_data} --test-feat-dir {clean_feat} "
                      f"--cmvn-feat-dir {feat_dir} --out {res_path} --tag {tag}",
                      f"/tmp/trainlogs/{tag}.eval.log"):
                continue
            d = json.loads(res_path.read_text(encoding="utf-8"))
            print(f"[done] {tag}: EER={d.get('eer'):.2f}%  ACC={d.get('acc_cls', float('nan')):.2f}%",
                  flush=True)

    print("[done] 结果在", results)


if __name__ == "__main__":
    main()
