"""生成受保护数据集（Stage 1 + Stage 2）。

用法：
    # Volto+（时域水印）
    python -m volto.scripts.make_protected --method volto_plus \
        --surrogate-ckpt ~/data/volto/runs/lstm_sv_clean/best.pt \
        --out-dir ~/data/volto/VoxCeleb1_volto_plus

    # 只做 Stage 1（消融）
    python -m volto.scripts.make_protected --method none --stage1-only ...
"""

import argparse
import json
import time
from pathlib import Path

import torch

from ..config import load_config
from ..data.manifest import SpeakerManifest
from ..protect.pipeline import ProtectPipeline, build_volto_star_config
from ..protect.surrogate import SurrogateSpeakerModel, load_cmvn_from_feat_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="~/data/volto/VoxCeleb1")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--method", default="volto_plus",
                    choices=["volto_plus", "volto_star", "none"])
    ap.add_argument("--split", default="train", help="train / test / all")
    ap.add_argument("--surrogate-ckpt", default="~/data/volto/runs/lstm_sv_clean/best.pt")
    ap.add_argument("--cmvn-feat-dir", default="~/data/volto/features/VoxCeleb1_clean",
                    help="辅助模型训练用的特征库（取 CMVN 统计量）")
    ap.add_argument("--volto-star-ckpt", default=None)
    ap.add_argument("--no-stage1", action="store_true")
    ap.add_argument("--stage1-cache", default=None,
                    help="Stage 1 结果缓存目录（不同方法共用，省掉重复的 ACO 搜索）")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--trigger-window-seconds", type=float, default=0.0,
                    help="触发位置「窗口锚定」长度（秒）。0 = 论文字面口径"
                         "（位置随波形总长缩放）；>0 时触发位置只与说话人序号有关，"
                         "，"
                         "）；trigger = 触发段局部 SNR")
    ap.add_argument("--trigger-kind", default=None, choices=["white", "spectral"],
                    help="水印图案种类（ 变体）：white=纯白高斯；"
                         "spectral=功率谱带说话人专属谱峰的有色高斯")
    ap.add_argument("--amplitude-search", default=None,
                    choices=["bisect", "ladder"],
                    help="触发幅度的下调方式（ 修复）：bisect=二分（默认）；"
                         "ladder=沿档位找第一个达标的幅度")
    ap.add_argument("--pesq-ref", default=None, choices=["stage1", "clean"],
                    help="PESQ 约束的参照音频：stage1（默认，参照 Stage-1 输出）；"
                         "clean（参照原始干净音频，即论文 Table II 的口径）")
    ap.add_argument("--strict-protocol", action="store_true",
                    help="使用修正后的口径：amplitude_search=ladder（修  的幅度"
                         "崩塌）+ pesq_ref=clean（论文 Table II 的音质口径，修 ）。"
                         "这会改变生成的数据集，需要重跑下游训练与评测；"
                         "不加时保持与现有 results/ 一致的主口径。")
    ap.add_argument("--wm-snr-db", type=float, default=None,
                    help="覆盖水印的整条音频目标 SNR（论文按数据集："
                         "Vox 7.91 / CMU 15.60 / FSC 12.29 dB）")
    args = ap.parse_args()

    cfg = load_config()
    # 修正口径（ + ）；显式的 --amplitude-search / --pesq-ref 优先级更高。
    if args.strict_protocol:
        cfg.set_path("protect.volto_plus.amplitude_search", "ladder")
        cfg.set_path("protect.volto_plus.pesq_ref", "clean")
        cfg.set_path("protect.volto_star.pesq_ref", "clean")
    if args.trigger_kind:
        cfg.set_path("protect.volto_plus.trigger_kind", args.trigger_kind)
    if args.amplitude_search:
        cfg.set_path("protect.volto_plus.amplitude_search", args.amplitude_search)
    if args.pesq_ref:
        cfg.set_path("protect.volto_plus.pesq_ref", args.pesq_ref)
    amp = cfg.get_path("protect.volto_plus.amplitude_search", "bisect")
    ref = cfg.get_path("protect.volto_plus.pesq_ref", "stage1")
    if amp == "bisect":
        print("[warn] amplitude_search=bisect：PESQ 非单调会让约 12% 样本的触发幅度"
              "被压到 ×0.016。修正口径请加 --strict-protocol 或 "
              "--amplitude-search ladder。")
    if ref == "stage1":
        print("[warn] pesq_ref=stage1：音质约束参照 Stage-1 输出，与论文 Table II 的"
              "「受保护音频 vs 原音频」不是同一口径；论文口径请加 "
              "--strict-protocol 或 --pesq-ref clean。")
    if args.wm_snr_db is not None:
        cfg.set_path("protect.volto_plus.snr_db", args.wm_snr_db)
        cfg.set_path("protect.volto_star.watermark_snr_db", args.wm_snr_db)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = SpeakerManifest(Path(args.data_dir).expanduser())

    ids = manifest.utts(args.split)
    if args.split == "all":
        ids = [r["utt_id"] for r in manifest.rows]
    if args.limit:
        ids = ids[: args.limit]
    print(f"待处理 {len(ids)} 条，方法={args.method}，stage1={not args.no_stage1}")

    surrogate = None
    if not args.no_stage1:
        cmvn = load_cmvn_from_feat_dir(args.cmvn_feat_dir)
        surrogate = SurrogateSpeakerModel(Path(args.surrogate_ckpt).expanduser(), device,
                                          cmvn=cmvn)

    vs = None
    if args.method == "volto_star":
        from ..protect.watermark_fd import VoltoStar
        vcfg = build_volto_star_config(cfg)
        vs = VoltoStar(vcfg, device)
        ck = torch.load(Path(args.volto_star_ckpt).expanduser(),
                        map_location=device, weights_only=False)
        vs.G.load_state_dict(ck["G"])
        vs.D.load_state_dict(ck["D"])
        print(f"载入 Volto* 生成器 {args.volto_star_ckpt}")

    pipe = ProtectPipeline(manifest, Path(args.out_dir).expanduser(), cfg,
                           surrogate=surrogate, volto_star=vs, device=device,
                           stage1_cache=args.stage1_cache,
                           trigger_window_s=args.trigger_window_seconds,
                           wm_snr_scope=args.wm_snr_scope)
    t0 = time.time()
    # method="none" = 只做 Stage 1（消融基线）；volto_plus / volto_star = Stage 1 + Stage 2
    pipe.run(ids, method=args.method, stage1=not args.no_stage1)
    dt = time.time() - t0
    print(f"[done] {len(ids)} 条用时 {dt:.1f}s，平均 {dt / max(len(ids), 1):.2f}s/样本")


if __name__ == "__main__":
    main()
