"""检查 Volto* 的频域水印是否真的被嵌进去、判别器能否还原。

论文式 (9)：L(D(Z(U(x̂) ⊕ G(tw))), tw) —— 判别器 D 要能从受保护音频里
把时域水印 tw 还原出来。本脚本做两件事：

  1) **相对还原误差**：|D(受保护音频) - tw| 在触发段上的相对误差，
     与「拿干净音频去还原」的误差对比。若前者明显更小，说明水印确实嵌入了；
  2) **触发段信噪比**：受保护音频 vs 干净音频在触发段上的残差 SNR。

用法：
    python -m volto.scripts.check_watermark_recovery \
        --volto-star-ckpt ~/data/volto/runs/volto_star_gen/last.pt \
        --data-dir ~/data/volto/VoxCeleb1 \
        --stage1-dir ~/data/volto/VoxCeleb1_stage1 --n 50
"""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from ..config import load_config
from ..data.manifest import SpeakerManifest
from ..protect.pipeline import build_volto_star_config, build_trigger_canvas
from ..protect.watermark_fd import VoltoStar


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--volto-star-ckpt", default="~/data/volto/runs/volto_star_gen/last.pt")
    ap.add_argument("--data-dir", default="~/data/volto/VoxCeleb1")
    ap.add_argument("--stage1-dir", default="~/data/volto/VoxCeleb1_stage1")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--snr-db", type=float, default=7.91)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_config()
    vcfg = build_volto_star_config(cfg)
    vs = VoltoStar(vcfg, device)
    ck = torch.load(Path(args.volto_star_ckpt).expanduser(), map_location=device,
                    weights_only=False)
    vs.G.load_state_dict(ck["G"])
    vs.D.load_state_dict(ck["D"])
    print(f"载入生成器 {args.volto_star_ckpt}")

    manifest = SpeakerManifest(Path(args.data_dir).expanduser())
    sdir = Path(args.stage1_dir).expanduser()
    proto = manifest.protocol_speakers()
    spk_index = {s: i for i, s in enumerate(proto)}
    rng = np.random.RandomState(0)

    rel_prot, rel_clean, seg_snr = [], [], []
    ids = manifest.utts("train")[: args.n]
    for uid in ids:
        row = manifest.by_id[uid]
        spk = row["speaker"]
        p1 = sdir / "audio" / spk / Path(row["audio"]).name
        p0 = manifest.audio_path(uid)
        if not p1.exists():
            continue
        xh, _ = sf.read(str(p1), dtype="float32")
        x0, _ = sf.read(str(p0), dtype="float32")
        L = min(len(xh), len(x0))
        xh, x0 = xh[:L], x0[:L]
        canvas = build_trigger_canvas(L, spk_index[spk], len(proto), 16000, 0.1, rng)
        ct = torch.from_numpy(canvas).to(device)
        xt = torch.from_numpy(np.ascontiguousarray(xh, dtype=np.float32)).to(device)
        with torch.no_grad():
            out = vs.embed(xt, ct, snr_db=args.snr_db)
            est = vs.recover(out).detach().cpu().numpy()
        mask = canvas != 0
        if mask.sum() == 0:
            continue
        num = float(np.sum((est[mask] - canvas[mask]) ** 2))
        den = float(np.sum(canvas[mask] ** 2)) + 1e-12
        rel_prot.append(np.sqrt(num / den))
        # 对照：拿「没加水印」的干净音频去还原
        with torch.no_grad():
            est0 = vs.recover(xt).detach().cpu().numpy()
        num0 = float(np.sum((est0[mask] - canvas[mask]) ** 2))
        rel_clean.append(np.sqrt(num0 / den))
        res = (out.detach().cpu().numpy() - xh)[mask]
        sig = xh[mask]
        p_s = float(np.sum(sig.astype(np.float64) ** 2)) + 1e-12
        p_n = float(np.sum(res.astype(np.float64) ** 2)) + 1e-12
        seg_snr.append(10 * np.log10(p_s / p_n))

    def m(x):
        return float(np.mean(x)) if len(x) else float("nan")

    out = {
        "n": len(rel_prot),
        "rel_err_protected": m(rel_prot),
        "rel_err_clean": m(rel_clean),
        "recovery_gain": (m(rel_clean) / m(rel_prot)) if m(rel_prot) > 0 else float("nan"),
        "trigger_snr_db": m(seg_snr),
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[done] -> {p}")


if __name__ == "__main__":
    main()
