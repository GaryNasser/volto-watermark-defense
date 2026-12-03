"""跑「方法 × 模型」的训练-评测矩阵，结果汇总到 results/。

用法：
    python -m volto.scripts.run_matrix --methods clean volto_plus \
        --models tdnn ecapa --epochs 60
断点续跑：已存在 results/<tag>.json 的组合会跳过。
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # 仓库根（语音识别/）
PKG_ROOT = ROOT / "volto"

# 数据集短名 -> 数据目录名（相对 ~/data/volto）
DATASET_NAMES = {
    "vox": "VoxCeleb1",
    "cmu": "CMU_Arctic",
    "fsc": "FluentSpeechCommands",
}


def dataset_dirs(ds: str):
    """返回 (clean 数据目录名, 方法 -> 受保护目录名, 方法 -> 特征库名)。"""
    name = DATASET_NAMES[ds]
    data_dirs = {"clean": name}
    feat_dirs = {"clean": f"{name}_clean"}
    for m in ("stage1", "volto_plus", "volto_star", "sn", "cuda",
              "emn", "rue", "tue", "wavefuzz"):
        data_dirs[m] = f"{name}_{m}"
        feat_dirs[m] = f"{name}_{m}"
    return name, data_dirs, feat_dirs


FAILED = []


def training_complete(run_dir: Path, epochs: int, patience: int = 12) -> bool:
    """判断一次训练是否真的跑完了。

    只看 best.pt 存在是不够的：训练中途被杀时也会留下 best.pt，
    那样会被误当成「已训练完成」直接拿去评测。
    判定：① train.py 写的 TRAINED 完成标记；或
         ② 训练日志跑到了最后一轮（epoch 编号从 0 开始，最后一个是 epochs-1）；
         ③ 或者触发了 early stop（最后一个 epoch 与最优 epoch 相差 >= patience）。
    """
    if not (run_dir / "best.pt").exists():
        return False
    if (run_dir / "TRAINED").exists():
        return True
    log_path = run_dir / "train_log.jsonl"
    if not log_path.exists():
        return False
    last, best_ep, best_eer = -1, None, None
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        ep = int(rec.get("epoch", -1))
        last = max(last, ep)
        eer = rec.get("val_eer")
        if eer is not None and (best_eer is None or eer < best_eer):
            best_eer, best_ep = eer, ep
    if last < 0:
        return False
    if last >= epochs - 1:
        return True
    if best_ep is not None and last - best_ep >= patience:
        return True
    return False


def sh(cmd: str, log_file=None):
    """执行一条命令。

    单个组合失败时不再中断整个矩阵——记下来继续跑下一个，最后统一汇报。
    之前一崩就整体退出，导致后面的组合全部没跑成。
    """
    print(f"$ {cmd}", flush=True)
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        cmd = f"{cmd} > {log_file} 2>&1"
    r = subprocess.run(cmd, shell=True, cwd=str(ROOT))
    if r.returncode != 0:
        print(f"!! 命令失败 ({r.returncode}): {cmd}", flush=True)
        if log_file:
            print(f"!! 日志尾部：", flush=True)
            try:
                tail = Path(log_file).read_text(encoding="utf-8", errors="replace").splitlines()[-25:]
                print("\n".join(tail), flush=True)
            except OSError:
                pass
        FAILED.append(cmd)
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=["clean"])
    ap.add_argument("--models", nargs="+", default=["tdnn", "ecapa"])
    ap.add_argument("--dataset", default="vox", choices=sorted(DATASET_NAMES),
                    help="数据集短名：vox / cmu / fsc")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--data-root", default="~/data/volto")
    ap.add_argument("--feat-root", default="~/data/volto/features")
    ap.add_argument("--run-root", default="~/data/volto/runs")
    ap.add_argument("--results", default="results")
    ap.add_argument("--suffix", default="", help="跑目录/结果文件的后缀（如 _closed）")
    ap.add_argument("--anchor-crop", default="watermark",
                    choices=["watermark", "watermark_fixed", "window", "none"],
                    help="训练时的裁剪协议：watermark=主口径（锚定到水印槽位）；"
                         "none=论文字面口径（随机裁剪，模型基本看不到水印段）")
    ap.add_argument("--trigger-seconds", type=float, default=0.1,
                    help="水印段长度（秒），锚定裁剪用；需与保护端一致")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    data_root = Path(args.data_root).expanduser()
    feat_root = Path(args.feat_root).expanduser()
    run_root = Path(args.run_root).expanduser()
    results = (ROOT / args.results)
    results.mkdir(parents=True, exist_ok=True)
    py = sys.executable

    ds_name, DS_DATA, DS_FEAT = dataset_dirs(args.dataset)
    print(f"[dataset] {args.dataset} -> {ds_name}", flush=True)
    for method in args.methods:
        if method not in DS_DATA:
            raise SystemExit(f"未知方法 {method}，可选：{sorted(DS_DATA)}")
        data_dir = data_root / DS_DATA[method]
        feat_dir = feat_root / DS_FEAT[method]
        clean_data = data_root / DS_DATA["clean"]
        clean_feat = feat_root / DS_FEAT["clean"]
        if not (data_dir / "manifest.jsonl").exists():
            print(f"[skip] 数据集不存在：{data_dir}")
            continue
        # 特征库
        if not (feat_dir / "index.json").exists():
            sh(f"{py} -m volto.scripts.precompute --data-dir {data_dir} --feat-dir {feat_dir}")
        for model in args.models:
            # 2D-conv 模型（ResNetSE/Res2Net/ERes2Net/CAM++）在 300 帧、8 GB
            # 显存下 batch 64 会贴边甚至 OOM；降到 32，训练时间约翻倍但稳定。
            batch_size = args.batch_size
            if model in ("res2net", "eres2net"):
                batch_size = min(16, args.batch_size)
            elif model in ("resnetse", "campplus"):
                batch_size = min(32, args.batch_size)
            tag = f"{model}_{method}{args.suffix}"
            res_path = results / f"{tag}.json"
            if res_path.exists() and not args.force:
                print(f"[skip] {tag} 已有结果")
                continue
            run_dir = run_root / tag
            tlog = f"/tmp/trainlogs/{tag}.log"
            if not training_complete(run_dir, args.epochs):
                # 上次训练可能中途被杀，只留下半截 best.pt；重训前先清掉，
                # 免得被当成「已训练完成」直接拿去评测。
                stale = run_dir / "best.pt"
                if stale.exists():
                    print(f"[retrain] {tag} 上次训练未跑完（epoch<{args.epochs}），丢弃旧 best.pt",
                          flush=True)
                    stale.unlink()
                # 训练用受保护数据，测试用干净数据（论文口径）
                if not sh(f"{py} -m volto.train --model {model} --data-dir {data_dir} "
                          f"--feat-dir {feat_dir} --test-data-dir {clean_data} "
                          f"--test-feat-dir {clean_feat} --out-dir {run_dir} "
                          f"--epochs {args.epochs} --batch-size {batch_size} "
                          f"--anchor-crop {args.anchor_crop} "
                          f"--trigger-seconds {args.trigger_seconds}",
                          log_file=tlog):
                    continue
            # 评测：测试音频取干净特征库，但 CMVN 用训练时的（受保护数据集的）统计量
            embed_bs = 8 if model in ("res2net", "eres2net") else 32
            sh(f"{py} -m volto.scripts.eval_speaker --ckpt {run_dir / 'best.pt'} "
               f"--data-dir {data_dir} --feat-dir {feat_dir} "
               f"--test-data-dir {clean_data} --test-feat-dir {clean_feat} "
               f"--cmvn-feat-dir {feat_dir} --embed-batch-size {embed_bs} "
               f"--out {res_path} --tag {tag}", log_file=tlog.replace(".log", ".eval.log"))
    if FAILED:
        print(f"\n[fail] {len(FAILED)} 条命令失败：", flush=True)
        for c in FAILED:
            print(f"  - {c}", flush=True)
        raise SystemExit(1)
    print(f"[done] 结果在 {results}")


if __name__ == "__main__":
    main()
