"""构造「部分受保护」的训练集（论文 Table VIII 的 protection rate 消融）。

论文 Table VIII：随机挑选 Vox 训练集里的一部分做保护（rate 从 0.1 到 0.9），
其余保持干净，然后训练模型看性能怎么随保护比例变化。本脚本把
「干净数据集」和「已受保护数据集」按比例混合成一个新数据集：

    抽中（rate）-> 用受保护音频
    没抽中        -> 用原始干净音频

输出目录里用**硬链接**（同盘时）指向原音频，不额外占空间。

用法：
    python -m volto.scripts.make_mixed_dataset \
        --clean-dir ~/data/volto/VoxCeleb1 \
        --protected-dir ~/data/volto/VoxCeleb1_volto_plus \
        --out-dir ~/data/volto/VoxCeleb1_mix20 \
        --ratio 0.2 --seed 0
"""

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np


def _link(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean-dir", default="~/data/volto/VoxCeleb1")
    ap.add_argument("--protected-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ratio", type=float, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="train")
    args = ap.parse_args()

    clean_dir = Path(args.clean_dir).expanduser()
    prot_dir = Path(args.protected_dir).expanduser()
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    clean_rows = [json.loads(l) for l in
                  (clean_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    prot_rows = [json.loads(l) for l in
                 (prot_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    prot_by_id = {r["utt_id"]: r for r in prot_rows}

    def rel_audio(row):
        parts = Path(row["audio"]).parts
        return "/".join(parts[-3:]) if len(parts) >= 3 and parts[-3] == "audio" \
            else "/".join(parts[-2:])

    def abs_audio(base: Path, row):
        parts = Path(row["audio"]).parts
        if len(parts) >= 3 and parts[-3] == "audio":
            return base.joinpath(*parts[-3:])
        return base.joinpath(*parts[-2:])

    rng = np.random.RandomState(args.seed)
    clean_by_id = {r["utt_id"]: r for r in clean_rows}
    # 只取指定 split（优先用 splits.json，没有 splits.json 时用 manifest 的 split 列）
    sp_src = clean_dir / "splits.json"
    if sp_src.exists():
        sp = json.loads(sp_src.read_text(encoding="utf-8"))
        ids = [u for u in sp.get(args.split, []) if u in clean_by_id]
    else:
        ids = [r["utt_id"] for r in clean_rows if r.get("split") == args.split]

    out_rows = []
    n_prot = 0
    for uid in ids:
        r = clean_by_id.get(uid)
        if r is None:
            continue
        take = uid in prot_by_id and rng.rand() < args.ratio
        src_row = prot_by_id[uid] if take else r
        src_base = prot_dir if take else clean_dir
        src = abs_audio(src_base, src_row)
        if not src.exists():
            continue
        rel = rel_audio(r)
        _link(src, out_dir / rel)
        out_rows.append({"utt_id": r["utt_id"], "speaker": r["speaker"],
                         "audio": rel, "text": r.get("text", ""),
                         "split": r.get("split", "")})
        n_prot += int(take)

    with (out_dir / "manifest.jsonl").open("w", encoding="utf-8") as fh:
        for r in out_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    sp = clean_dir / "splits.json"
    if sp.exists():
        shutil.copy2(sp, out_dir / "splits.json")
    print(f"[done] {out_dir}：{len(out_rows)} 条，其中受保护 {n_prot} 条 "
          f"({100.0 * n_prot / max(len(out_rows), 1):.1f}%，目标 {args.ratio * 100:.0f}%）")


if __name__ == "__main__":
    main()
