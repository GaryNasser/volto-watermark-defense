"""端到端冒烟测试：少量样本跑通「训练基座 -> 保护流水线 -> 指标」。

不依赖训练好的模型的部分会给出明确报错，指向下一步该做什么。
"""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from ..config import load_config
from ..data.manifest import SpeakerManifest
from ..metrics.quality import pesq_score, snr_db
from ..protect.pipeline import ProtectPipeline, build_volto_star_config
from ..protect.stft import roundtrip_snr
from ..protect.surrogate import SurrogateSpeakerModel, load_cmvn_from_feat_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="~/data/volto/VoxCeleb1")
    ap.add_argument("--surrogate-ckpt", default="~/data/volto/runs/lstm_sv_clean/best.pt")
    ap.add_argument("--cmvn-feat-dir", default="~/data/volto/features/VoxCeleb1_clean",
                    help="辅助模型训练用的特征库（取 CMVN 统计量）")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--method", default="volto_plus",
                    choices=["volto_plus", "volto_star"])
    ap.add_argument("--out-dir", default="~/data/volto/smoke")
    args = ap.parse_args()

    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}")

    # 1) STFT round-trip 自检
    x = torch.randn(16000, device=device) * 0.05
    snr = roundtrip_snr(x, n_fft=cfg.protect.stft.n_fft,
                        hop_length=cfg.protect.stft.hop_length,
                        win_length=cfg.protect.stft.win_length)
    print(f"[1] STFT round-trip SNR = {snr:.1f} dB  ({'OK' if snr > 60 else 'FAIL'})")
    assert snr > 60, "STFT/iSTFT 参数不自洽"

    manifest = SpeakerManifest(Path(args.data_dir).expanduser())
    ids = manifest.utts("train")[: args.n]

    # 2) 辅助模型
    cmvn = load_cmvn_from_feat_dir(args.cmvn_feat_dir)
    sur = SurrogateSpeakerModel(Path(args.surrogate_ckpt).expanduser(), device, cmvn=cmvn)

    # 3) 保护流水线
    vs = None
    if args.method == "volto_star":
        vs = VoltoStar = None
        from ..protect.watermark_fd import VoltoStar
        vs = VoltoStar(build_volto_star_config(cfg), device)
    pipe = ProtectPipeline(manifest, Path(args.out_dir).expanduser(), cfg,
                           surrogate=sur, volto_star=vs, device=device)
    rows = pipe.run(ids, method=args.method, stage1=True)

    # 4) 质量汇总
    pesqs, snrs = [], []
    for uid, r in zip(ids, rows):
        src = manifest.audio_path(uid)
        ref, _ = sf.read(str(src), dtype="float32")
        deg, _ = sf.read(str(Path(args.out_dir).expanduser() / r["audio"]), dtype="float32")
        pesqs.append(pesq_score(ref, deg))
        snrs.append(snr_db(ref, deg))
    print(f"[4] PESQ: mean={np.nanmean(pesqs):.3f} min={np.nanmin(pesqs):.3f} "
          f"(阈值 1.99)")
    print(f"    SNR : mean={np.nanmean(snrs):.2f} dB min={np.nanmin(snrs):.2f} dB (阈值 6)")


if __name__ == "__main__":
    main()
