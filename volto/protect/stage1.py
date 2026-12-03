"""Stage 1 完整流程：纵向裁剪（阈值二分）+ 横向裁剪（ACO）。

输出 x̂：说话人相关信号被削弱、但感知质量尽量保持的音频。

两种口径（config.protect.longitudinal.mode）：
  "band" 论文口径：把"幅度低于 t 的频率"整体去掉（频带峰值低于 t 的整条频带被抹掉）；
  "cell" 消融口径：逐时频单元做幅度门限（会明显损伤音质，仅用于对照）。

合成方式（config.protect.combine）：
  "aco"  仅用 ACO 选出的频带集合 W_re（默认）；
  "long" 仅用纵向裁剪（把候选池里的频带全部去掉）；
  "both" 两者取并集。
"""

from dataclasses import dataclass

import numpy as np
import torch

from ..metrics.quality import pesq_score, snr_db
from .aco import LateralACO
from .longitudinal import search_threshold
from .pool import candidate_pool
from .stft import istft, stft


@dataclass
class Stage1Output:
    audio: torch.Tensor
    threshold: float
    long_sim: float
    aco_bins: list
    aco_sim: float
    aco_pesq: float
    pesq: float
    snr: float
    found: bool
    fallback: bool = False     # ACO 未达成误识别时是否回退到纵向裁剪


class Stage1Protector:
    def __init__(self, surrogate, cfg, device=None, seed=42, log=print):
        self.surrogate = surrogate
        self.cfg = cfg
        self.device = device or torch.device("cuda")
        self.rng = np.random.RandomState(seed)
        self.log = log

    def protect(self, wav: torch.Tensor) -> Stage1Output:
        """wav: (L,) float32 时域波形（device 上）。"""
        cfg = self.cfg
        L = wav.shape[-1]
        orig = wav.detach().clone()

        X = stft(wav, **cfg.stft)
        mag = X.abs()

        # 相似度只在固定长度的窗口上计算：辅助模型就是按 data.crop_seconds 训练的，
        # 用同样长度的窗口既贴合训练分布，又把 ACO 的评估代价降下来。
        sim_sec = getattr(cfg, "sim_seconds", None)
        if sim_sec:
            n_sim = min(L, int(sim_sec * 16000))
        else:
            n_sim = L
        ref_emb = self.surrogate.embed(orig[:n_sim].unsqueeze(0))[0]

        def sim_fn(batch):
            return self.surrogate.similarity_to(batch[:, :n_sim], ref_emb)

        orig_np = orig.detach().cpu().numpy()

        # 搜索过程中 PESQ 只在固定长度的窗口上算（控制 CPU 开销），
        # 最终上报的 PESQ 仍然对整条音频计算。
        pesq_sec = getattr(cfg, "pesq_seconds", None)
        if pesq_sec:
            n_pesq = min(L, int(pesq_sec * 16000))
        else:
            n_pesq = L
        orig_ref_pesq = orig_np[:n_pesq]

        def pesq_fn(batch_np):
            return [pesq_score(orig_ref_pesq, d[:n_pesq]) for d in batch_np]

        # --- 纵向裁剪：阈值搜索 ---
        budget = float(getattr(cfg.aco, "energy_budget", 0.0) or 0.0)
        lr = search_threshold(
            X, mag, L, sim_fn,
            n_grid=getattr(cfg.longitudinal, "n_grid", 48),
            n_refine=getattr(cfg.longitudinal, "n_refine", 16),
            keep_thresh=cfg.aco.sim_keep,
            stat=getattr(cfg.longitudinal, "stat", "peak"),
            mode=getattr(cfg.longitudinal, "mode", "band"),
            budget=budget,
        )
        self.log(f"  纵向: t*={lr.threshold:.5f} (m={lr.max_amp:.5f}) sim={lr.sim:.4f} "
                 f"found={lr.found}")

        # --- 横向裁剪：ACO ---
        aco = LateralACO(X, mag, L, sim_fn, pesq_fn, cfg.aco,
                         seed=self.rng.randint(0, 2 ** 31 - 1),
                         device=self.device, log=self.log)
        res = aco.run(lr.threshold, lr.max_amp,
                      stat=getattr(cfg.longitudinal, "stat", "peak"))
        self.log(f"  横向: |W_re|={len(res.bins)} sim={res.sim:.4f} pesq={res.pesq:.3f} "
                 f"eff={res.eff:.4f} 轮数={res.iterations} 池={res.n_pool}")

        # --- 合成最终音频 ---
        mode = getattr(cfg, "combine", "aco")
        Xm = X.clone()
        if mode == "cell":
            Xm[mag < lr.threshold] = 0
        if mode in ("long", "both"):
            # 纵向裁剪：候选池里的频带整体去掉
            long_pool = candidate_pool(
                mag, lr.threshold, budget=budget,
                stat=getattr(cfg.longitudinal, "stat", "peak"))
            if long_pool:
                idx = torch.as_tensor(long_pool, dtype=torch.long, device=self.device)
                Xm[idx, :] = 0
        if mode in ("aco", "both"):
            for w in res.bins:
                Xm[w, :] = 0
        fallback = False
        if mode == "aco" and not res.ok:
            # ACO 选出的频带不足以达成误识别 -> 退回纵向裁剪（保护优先）
            Xm = X.clone()
            long_pool = candidate_pool(
                mag, lr.threshold, budget=budget,
                stat=getattr(cfg.longitudinal, "stat", "peak"))
            if long_pool:
                idx = torch.as_tensor(long_pool, dtype=torch.long, device=self.device)
                Xm[idx, :] = 0
            fallback = True
            self.log("  ACO 未达成误识别 -> 回退到纵向裁剪结果")
        out = istft(Xm, length=L)
        out = torch.clamp(out, -1.0, 1.0)

        deg = out.detach().cpu().numpy()
        return Stage1Output(
            audio=out,
            threshold=lr.threshold,
            long_sim=lr.sim,
            aco_bins=res.bins,
            aco_sim=res.sim,
            aco_pesq=res.pesq,
            pesq=pesq_score(orig_np, deg),
            snr=snr_db(orig_np, deg),
            found=lr.found,
            fallback=fallback,
        )
