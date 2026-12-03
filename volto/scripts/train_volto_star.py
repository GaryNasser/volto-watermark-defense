"""训练 Volto* 的频域生成器/判别器（论文 Fig.3 的训练流程）。

对每条语音构造：
    canvas = 全长时域画布，第 i 个时间区间放 Gaussian 噪声（水印 tw）
    spec   = U(x̂) ⊕ G(canvas)
    x̃     = Z(spec)
    D 从 spec 还原出时域水印

x̂ 用 stage-1 输出（若提供），损失目标 x 用原始干净音频（论文式 7/8）。
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset

from ..config import load_config
from ..data.manifest import SpeakerManifest
from ..protect.pipeline import build_volto_star_config
from ..protect.watermark_fd import VoltoStar, build_trigger_canvas


class WatermarkPairs(Dataset):
    """返回 (x̂, x, canvas)。x̂ 为 stage-1 音频（可为干净音频），x 为原始音频。"""

    def __init__(self, manifest, utt_ids, stage1_dir=None, sample_rate=16000,
                 crop_seconds=4.0, trigger_seconds=0.1, seed=42):
        self.manifest = manifest
        self.utt_ids = list(utt_ids)
        self.stage1_dir = Path(stage1_dir).expanduser() if stage1_dir else None
        self.sr = sample_rate
        self.crop = int(crop_seconds * sample_rate)
        self.trigger_seconds = trigger_seconds
        self.seed = seed
        # 说话人编号与保护流水线（protect/pipeline.py）以及水印验证
        # （scripts/verify_watermark.py）完全一致，三者都用 protocol_speakers()
        # （闭集协议的 50 人）。若这里用 manifest.speakers（clean 镜像是 120 人），
        # 波形被切成 120 段而不是 50 段，触发位置与实际应用/验证时对不上，
        # 生成器就会在它从未见过的画布位置上被训练。
        self.all_speakers = manifest.protocol_speakers()
        self.n_speakers = len(self.all_speakers)
        self.spk_index = {s: i for i, s in enumerate(self.all_speakers)}

    def __len__(self):
        return len(self.utt_ids)

    def _read(self, path):
        wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        return wav

    def __getitem__(self, i):
        uid = self.utt_ids[i]
        row = self.manifest.by_id[uid]
        x = self._read(self.manifest.audio_path(uid))
        if self.stage1_dir is not None:
            p1 = self.stage1_dir / "audio" / row["speaker"] / Path(row["audio"]).name
            if p1.exists():
                xh = self._read(p1)
            else:
                xh = x
        else:
            xh = x

        n = min(len(x), len(xh))
        x, xh = x[:n], xh[:n]
        if n > self.crop:
            s = np.random.randint(0, n - self.crop + 1)
            x, xh = x[s:s + self.crop], xh[s:s + self.crop]
        else:
            x = np.pad(x, (0, self.crop - n))
            xh = np.pad(xh, (0, self.crop - n))

        rng = np.random.RandomState(self.seed + i)
        spk_i = self.spk_index[row["speaker"]]
        canvas = build_trigger_canvas(len(x), spk_i, self.n_speakers, self.sr,
                                      self.trigger_seconds, rng)
        return (torch.from_numpy(np.ascontiguousarray(xh)),
                torch.from_numpy(np.ascontiguousarray(x)),
                torch.from_numpy(canvas))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="~/data/volto/VoxCeleb1")
    ap.add_argument("--stage1-dir", default=None)
    ap.add_argument("--out-dir", default="~/data/volto/runs/volto_star_gen")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=0, help=">0 时限制每轮步数")
    ap.add_argument("--max-minutes", type=float, default=45.0,
                    help=">0 时限制总训练时长（分钟），到点就保存并退出；"
                         "用来在 8 GB 笔记本 GPU 上给这段没有明确预算的训练兜底")
    ap.add_argument("--fidelity-target", default="stage1", choices=["stage1", "orig"],
                    help="式 7/8 的保真目标：stage1=贴近受保护音频 x̂（默认）；"
                         "orig=贴近原始音频 x（论文式 7/8 的字面写法）。"
                         "取 orig 时生成器会把 Stage-1 的扰动还原掉（输出与原音频"
                         "的谱 L1 距离 0.00012，而 Stage-1 本身是 0.01125），"
                         "等于取消保护，与论文消融（Volto* 比单阶段更伤模型）矛盾")
    args = ap.parse_args()

    cfg = load_config()
    vcfg = build_volto_star_config(cfg)
    vcfg.epochs = args.epochs
    vcfg.batch_size = args.batch_size
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    manifest = SpeakerManifest(Path(args.data_dir).expanduser())
    ids = manifest.utts("train")
    ds = WatermarkPairs(manifest, ids, args.stage1_dir,
                        trigger_seconds=cfg.protect.volto_star.get("trigger_seconds", 0.1))
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                    num_workers=args.num_workers, drop_last=True)
    print(f"Volto* 训练：{len(ds)} 条 / {len(dl)} 步每轮，保真目标 = {args.fidelity_target}")

    vs = VoltoStar(vcfg, device)
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"
    start = time.time()

    for epoch in range(args.epochs):
        agg = {}
        n = 0
        for k, (xh, x, canvas) in enumerate(dl):
            xh = xh.to(device)
            x = x.to(device)
            canvas = canvas.to(device)
            # 式 7/8 的保真目标：默认贴近受保护音频 x̂（只加水印、不还原 Stage-1）
            target = xh if args.fidelity_target == "stage1" else x
            stats = vs.train_step(xh, canvas, target)
            for k2, v in stats.items():
                agg[k2] = agg.get(k2, 0.0) + v
            n += 1
            if args.max_steps and n >= args.max_steps:
                break
        rec = {k2: v / max(n, 1) for k2, v in agg.items()}
        rec["epoch"] = epoch
        rec["elapsed"] = time.time() - start
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(f"epoch {epoch:3d} " + " ".join(f"{k2}={v:.5f}" for k2, v in rec.items()
                                              if k2 not in ("epoch", "elapsed")),
              flush=True)
        # 只有权重全部有限时才覆盖 last.pt：NaN 权重一旦存下来，
        # 后面 1e 用它生成的数据集会全是 NaN。
        if all(torch.isfinite(v).all() for v in vs.G.state_dict().values()):
            torch.save({"G": vs.G.state_dict(), "D": vs.D.state_dict(),
                        "config": vcfg.__dict__}, out_dir / "last.pt")
        else:
            print(f"[warn] 第 {epoch} 轮权重含非有限值，跳过保存", flush=True)
        # 时间预算兜底：这段训练没有明确预算；在 8 GB 笔记本 GPU 上单步可能
        # 要几百毫秒到几秒，无上限的话整条流水线会卡在这里。
        if args.max_minutes and (time.time() - start) > args.max_minutes * 60:
            print(f"[time-budget] 已训练 {args.max_minutes} 分钟，停止并保存 last.pt", flush=True)
            break

    print(f"[done] -> {out_dir}")


if __name__ == "__main__":
    main()
