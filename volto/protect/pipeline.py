"""端到端保护流水线：把一个 split 的音频变成受保护数据集。

流程（论文 Fig.1）：
    x  --Stage1-->  x̂  --Stage2-->  x̃
    Stage1 = 纵向裁剪（二分阈值） + 横向裁剪（ACO）
    Stage2 = Volto+（时域高斯触发）/ Volto*（频域 U-Net 生成器）

输出目录结构与干净数据集保持一致：
    <out_dir>/audio/<speaker>/<file>.wav
    <out_dir>/manifest.jsonl
    <out_dir>/splits.json
这样后续的特征预计算、训练脚本可以完全复用。
"""

import json
import os
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from ..data.manifest import SpeakerManifest
from ..metrics.quality import pesq_score, snr_db
from .stage1 import Stage1Protector
from .watermark_fd import VoltoStar, VoltoStarConfig, build_trigger_canvas
from .watermark_td import apply_volto_plus, set_pattern_kind


def save_wav(path, wav: np.ndarray, sr=16000):
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.clip(wav, -1.0, 1.0)
    sf.write(str(path), x, sr, subtype="PCM_16")


def build_volto_star_config(cfg) -> VoltoStarConfig:
    vs = cfg.get("protect", {}).get("volto_star", {})
    st = cfg.get("protect", {}).get("stft", {})
    return VoltoStarConfig(
        n_fft=st.get("n_fft", 512),
        win_length=st.get("win_length", 400),
        hop_length=st.get("hop_length", 160),
        hidden=vs.get("hidden", 32),
        perturb_scale=vs.get("perturb_scale", 0.05),
        watermark_snr_db=vs.get("watermark_snr_db",
                                cfg.get("protect", {}).get("volto_plus", {}).get("snr_db", 7.91)),
        snr_floor_db=vs.get("snr_floor_db", 10.0),
        max_scale=vs.get("max_scale", 50.0),
        lambda_time=vs.get("lambda_time", 1.0),
        lambda_freq=vs.get("lambda_freq", 1.0),
        lambda_wm=vs.get("lambda_wm", 1.0),
        lr_g=vs.get("lr_g", 1e-4),
        lr_d=vs.get("lr_d", 1e-4),
        epochs=vs.get("epochs", 200),
        batch_size=vs.get("batch_size", 16),
        trigger_seconds=cfg.get("protect", {}).get("volto_plus", {}).get("trigger_seconds", 0.1),
    )


class ProtectPipeline:
    def __init__(self, manifest: SpeakerManifest, out_dir, cfg,
                 surrogate=None, volto_star=None, device=None, log=print,
                 stage1_cache=None, trigger_window_s=0.0, wm_snr_scope="whole"):
        self.manifest = manifest
        self.out_dir = Path(out_dir).expanduser()
        self.cfg = cfg
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.surrogate = surrogate
        self.volto_star = volto_star
        self.log = log
        # 触发段的「窗口锚定」长度（秒）。0 = 论文字面口径（位置随波形长度缩放）；
        # >0 时触发位置只与说话人序号有关。
        self.trigger_window = int(round(trigger_window_s * 16000)) if trigger_window_s else None
        # 水印 SNR 的标定口径：whole = 整条音频残差 SNR（主口径）；
        # trigger = 触发段局部 SNR（论文正文的另一种自洽读法）。
        self.wm_snr_scope = wm_snr_scope
        self.all_speakers = manifest.protocol_speakers()
        self.n_speakers = len(self.all_speakers)
        self.spk_index = {s: i for i, s in enumerate(self.all_speakers)}
        # Stage 1 结果缓存：Stage-1-only / Volto+ / Volto* 三种方法的 Stage 1 完全相同，
        # 缓存后只算一次（ACO 搜索是整条流水线里最贵的一步）。
        self.stage1_cache = Path(stage1_cache).expanduser() if stage1_cache else None
        if self.stage1_cache:
            self.stage1_cache.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, utt_id):
        row = self.manifest.by_id[utt_id]
        return self.stage1_cache / row["speaker"] / (Path(row["audio"]).stem + ".wav")

    # ---------- 单条 ----------
    def protect_one(self, utt_id, method="volto_plus", stage1=True, seed=0):
        row = self.manifest.by_id[utt_id]
        src = self.manifest.audio_path(utt_id)
        wav, sr = sf.read(str(src), dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        assert sr == 16000, f"{utt_id} 采样率 {sr}"

        info = {"utt_id": utt_id, "speaker": row["speaker"], "method": method}
        x = torch.from_numpy(np.asarray(wav, dtype=np.float32)).to(self.device)

        # ---- 计时（论文 Table IV 的口径：只算「特征移除 + 水印嵌入」，
        # 不含音质评估这类测量开销）----
        t_stage1 = 0.0
        t_stage2 = 0.0
        _t = time.time()

        # Stage 1
        xh = x
        if stage1 and self.surrogate is not None:
            cpath = self._cache_path(utt_id)
            if cpath.exists():
                xh_np = sf.read(str(cpath), dtype="float32")[0]
                xh = torch.from_numpy(np.asarray(xh_np, dtype=np.float32)).to(self.device)
                info.update({"stage1_cached": True})
            else:
                p1 = Stage1Protector(self.surrogate, self.cfg.protect, self.device,
                                     seed=seed, log=self.log)
                out1 = p1.protect(x)
                xh = out1.audio
                info.update({"t_star": out1.threshold, "long_sim": out1.long_sim,
                             "aco_sim": out1.aco_sim, "aco_pesq": out1.aco_pesq,
                             "n_aco_bins": len(out1.aco_bins), "fallback": out1.fallback})
                cpath.parent.mkdir(parents=True, exist_ok=True)
                sf.write(str(cpath), np.clip(xh.detach().cpu().numpy(), -1, 1), 16000,
                         subtype="PCM_16")
        t_stage1 = time.time() - _t
        _t = time.time()
        xh_np = xh.detach().cpu().numpy()

        # Stage 2
        rng = np.random.RandomState(seed)
        spk_i = self.spk_index[row["speaker"]]
        if method == "volto_plus":
            vp = self.cfg.protect.volto_plus
            set_pattern_kind(vp.get("trigger_kind", "white"))
            xf, noise, snr, p = apply_volto_plus(
                xh_np, spk_i, self.n_speakers, 16000,
                vp.get("trigger_seconds", 0.1), vp.get("snr_db", 7.91),
                rng, min_pesq=vp.get("min_pesq", 1.99),
                pesq_fn=lambda a, b: pesq_score(a, b), log=self.log,
                window_len=self.trigger_window, snr_scope=self.wm_snr_scope,
                amplitude_search=vp.get("amplitude_search", "bisect"),
                pesq_ref=(wav if vp.get("pesq_ref") == "clean" else None))
            info.update({"watermark_snr_target": vp.get("snr_db", 7.91),
                         "watermark_snr_db": snr, "watermark_pesq": p})
        elif method == "volto_star":
            assert self.volto_star is not None, "Volto* 需要先训练生成器"
            vs_cfg = self.cfg.protect.volto_star
            canvas = build_trigger_canvas(len(xh_np), spk_i, self.n_speakers, 16000,
                                          vs_cfg.get("trigger_seconds", 0.1),
                                          rng, window_len=self.trigger_window)
            ct = torch.from_numpy(canvas).to(self.device)
            # 音质兜底：与 Volto+ 的做法一致（幅度不够就往下调），
            # 区别是 Volto+ 调的是触发段的幅度，Volto* 调的是整个频域扰动的
            # 水印 SNR（每档 -3 dB，扰动幅度按 10^(-snr/20) 缩放）。
            min_pesq = vs_cfg.get("min_pesq", 1.99)
            # 音质约束的参照：默认 Stage-1 输出（与已生成数据集一致）；
            # pesq_ref="clean" 时改为原始音频（论文 Table II 的 PESQ 列口径）。
            pref = (np.asarray(wav, dtype=np.float32)
                    if vs_cfg.get("pesq_ref", "stage1") == "clean" else xh_np)
            snr0 = vs_cfg.get("watermark_snr_db",
                              self.cfg.protect.volto_plus.get("snr_db", 7.91))
            p = None
            for snr in (snr0, snr0 - 3, snr0 - 6, snr0 - 9):
                with torch.no_grad():
                    xf = self.volto_star.embed(xh, ct, snr_db=snr).detach().cpu().numpy()
                p = pesq_score(pref, xf)
                if p >= min_pesq:
                    break
            info.update({"watermark_pesq": p, "watermark_snr_db": snr})
        elif method == "none":
            xf = xh_np          # 只做 Stage 1（消融用）
        else:
            raise ValueError(f"未知方法 {method}")
        t_stage2 = time.time() - _t

        info["pesq_vs_orig"] = pesq_score(wav, xf)
        info["snr_vs_orig"] = snr_db(wav, xf)
        info["snr_vs_stage1"] = snr_db(xh_np, xf)
        info["t_stage1_s"] = t_stage1
        info["t_stage2_s"] = t_stage2
        return xf, info

    # ---------- 批量 ----------
    def run(self, utt_ids, method="volto_plus", stage1=True, out_audio_sub="audio"):
        manifest_path = self.out_dir / "manifest.jsonl"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        quality = []
        t_stage1_sum = 0.0
        t_stage2_sum = 0.0
        t_total = time.time()
        for k, uid in enumerate(utt_ids):
            xf, info = self.protect_one(uid, method=method, stage1=stage1, seed=k)
            row = self.manifest.by_id[uid]
            dest = self.out_dir / out_audio_sub / row["speaker"] / Path(row["audio"]).name
            save_wav(dest, xf)
            rows.append({"utt_id": uid, "speaker": row["speaker"],
                         "audio": str(dest.relative_to(self.out_dir)).replace("\\", "/"),
                         "text": row.get("text", ""), "split": row.get("split", "")})
            quality.append({k2: v for k2, v in info.items() if k2 != "utt_id"})
            t_stage1_sum += float(info.get("t_stage1_s", 0.0))
            t_stage2_sum += float(info.get("t_stage2_s", 0.0))
            if (k + 1) % 100 == 0:
                self.log(f"  已处理 {k + 1}/{len(utt_ids)}")
        t_total = time.time() - t_total
        with manifest_path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        qpath = self.out_dir / "quality.jsonl"
        with qpath.open("w", encoding="utf-8") as fh:
            for r in quality:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        # 生成耗时（论文 Table IV 的口径：只算特征移除 + 水印嵌入）
        n = max(len(utt_ids), 1)
        timing = {
            "method": method,
            "n": len(utt_ids),
            "stage1_s": t_stage1_sum,
            "stage2_s": t_stage2_sum,
            "generation_s": t_stage1_sum + t_stage2_sum,
            "per_example_s": (t_stage1_sum + t_stage2_sum) / n,
            "total_wall_s": t_total,
            "per_example_wall_s": t_total / n,
        }
        (self.out_dir / "timing.json").write_text(
            json.dumps(timing, ensure_ascii=False, indent=2), encoding="utf-8")
        # 复制 splits
        src_splits = self.manifest.dir / "splits.json"
        if src_splits.exists():
            (self.out_dir / "splits.json").write_text(
                src_splits.read_text(encoding="utf-8"), encoding="utf-8")
        self.log(f"[protect] 写出 {len(rows)} 条 -> {self.out_dir}")
        return rows
