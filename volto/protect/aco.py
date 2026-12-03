"""Stage 1 第二步：横向裁剪（ACO，Algorithm 1 的 2) Lateral Cropping）。

论文要点：
  * 候选池 W_cand = {w : 幅度低于阈值 t 的频率}（保证不可感知）；
  * 每个频率的初始权重 wt_i = 1 - s_i，s_i = 单独去掉该频率后的相似度（越低越关键）；
  * 蚂蚁从 top-10 关键频率中随机选起点，随后按
        prob(w_i) = α·wt_i + β·phero_i   (式 3)
    逐步选择要移除的频率；
  * 精英策略：每轮结束后，信息素衰减 phero *= r (式 5)，精英路径加强 phero_i += eff (式 6)；
  * 效率  eff = λ·(1 - s) + φ·PESQ/4.5   (式 4)；
  * 单只蚂蚁终止条件：相似度 < 0.3 / 移除次数 > 200 / 候选池耗尽。

实现约定：
  * "移除频率 w" = 把该频带在所有时间帧上整体置零（整带移除）；
  * 候选池的"幅度"沿用纵向裁剪的口径（频带峰值），并额外受能量预算约束
    （见 protect/pool.py）：池子只装"总能量占比 <= energy_budget"的频带，
    这样 SNR 有下界（论文要求 > 6 dB），而相似度仍能降到 0.6 以下；
  * 蚂蚁在路径上的每个评估点都会参与精英评选，取沿途效率最高的状态；
    所有蚂蚁走到池耗尽时也不会退化成同一个解；
  * 搜索过程中只对"当前相似度最低"的那只蚂蚁算 PESQ（式 4 的效率函数），
    其余蚂蚁只用相似度排序，以控制 CPU 开销。
"""

from dataclasses import dataclass, field

import numpy as np
import torch

from .pool import candidate_pool
from .stft import istft


@dataclass
class ACOResult:
    bins: list = field(default_factory=list)
    sim: float = 1.0
    pesq: float = 1.0
    eff: float = 0.0
    iterations: int = 0
    n_pool: int = 0
    ok: bool = True          # 是否达到"误识别"（sim < sim_keep）
    trace: list = field(default_factory=list)   # (已移除频带数, 相似度) 搜索轨迹


class LateralACO:
    """在给定频谱上搜索要横向裁剪掉的频率集合。

    sim_fn : (B, L) 波形 -> (B,) 与参考样本的相似度
    pesq_fn: (B, L) 波形（numpy, float32）-> (B,) PESQ
    """

    def __init__(self, X, mag, length, sim_fn, pesq_fn, cfg, seed=42,
                 device=None, batch_size=64, log=None):
        self.X = X
        self.mag = mag
        self.length = length
        self.sim_fn = sim_fn
        self.pesq_fn = pesq_fn
        self.cfg = cfg
        self.rng = np.random.RandomState(seed)
        self.device = device or X.device
        self.batch_size = batch_size
        self.log = log or (lambda *a, **k: None)
        # 搜索轨迹：(已移除频带数, 相似度)，供对照论文 Fig. 2 画曲线
        self.trace: list = []

    # ---------- 掩码构造 ----------
    def _masked_spec(self, removals):
        """removals: list of bin index lists -> (B, F, T) 频谱（被选中的频带整体置零）。"""
        B = len(removals)
        Xb = self.X.unsqueeze(0).expand(B, *self.X.shape).clone()
        for i, R in enumerate(removals):
            if len(R) == 0:
                continue
            idx = torch.as_tensor(R, dtype=torch.long, device=self.X.device)
            Xb[i, idx, :] = 0
        return Xb

    def _audio_of(self, removals):
        Xb = self._masked_spec(removals)
        return istft(Xb, length=self.length)

    def _sims(self, removals):
        out = []
        for s in range(0, len(removals), self.batch_size):
            chunk = removals[s:s + self.batch_size]
            wav = self._audio_of(chunk)
            out.append(self.sim_fn(wav).detach().cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)

    def _pesq(self, removals):
        out = []
        for s in range(0, len(removals), self.batch_size):
            chunk = removals[s:s + self.batch_size]
            wav = self._audio_of(chunk).detach().cpu().numpy()
            out.append(np.asarray(self.pesq_fn(wav), dtype=np.float64))
        return np.concatenate(out) if out else np.zeros(0)

    # ---------- 主流程 ----------
    def run(self, threshold: float, max_amp: float, stat: str = "peak") -> ACOResult:
        cfg = self.cfg
        F = self.X.shape[0]

        # 候选池：幅度低于阈值 t 的频率，并受能量预算约束（见 protect/pool.py）
        budget = float(getattr(cfg, "energy_budget", 0.0) or 0.0)
        pool = candidate_pool(self.mag, threshold, budget=budget, stat=stat,
                              max_bins=cfg.topk_candidates)
        if len(pool) == 0:
            bin_amp = self.mag.max(dim=1).values
            k = min(cfg.topk_candidates, F)
            pool = list(np.argsort(bin_amp)[:k].tolist())
        self.pool = pool

        # 1) 关键度：单独移除每个候选频率后的相似度 s_i
        sims = self._sims([[w] for w in pool])
        s_i = np.clip(sims, -1.0, 1.0)
        wt = 1.0 - s_i                                       # 越大越关键
        phero = np.ones(len(pool), dtype=np.float64)

        order = np.argsort(-wt)
        start_pool = [int(i) for i in order[: max(1, cfg.start_pool)]]

        best = ACOResult(n_pool=len(pool))
        best_ok = None                      # 只保留"已达成误识别"的候选
        max_remove = min(cfg.max_remove, len(pool))
        for it in range(cfg.iterations):
            # 5 只蚂蚁并行推进（各自独立选点，评估时批量送入模型）
            ants = [{"removed": [int(self.rng.choice(start_pool))], "done": False}
                    for _ in range(cfg.n_ants)]
            for step in range(max_remove):
                active = [a for a in ants if not a["done"]]
                if not active:
                    break
                for a in active:
                    mask = np.zeros(len(pool), dtype=bool)
                    mask[a["removed"]] = True
                    probs = cfg.alpha * wt + cfg.beta * phero
                    probs[mask] = 0.0
                    if probs.sum() <= 0:
                        a["done"] = True
                        continue
                    probs = probs / probs.sum()
                    a["removed"].append(int(self.rng.choice(len(pool), p=probs)))
                if (step + 1) % max(1, cfg.eval_every) == 0:
                    cand = [[pool[i] for i in a["removed"]] for a in active]
                    sims = self._sims(cand)
                    for a, c, s in zip(active, cand, sims):
                        self.trace.append((len(c), float(s)))
                    for a, s in zip(active, sims):
                        if float(s) < cfg.sim_stop:
                            a["done"] = True
                    # 只对当前最"有效"的蚂蚁算 PESQ（式 4）；
                    # PESQ 是 CPU 密集操作（每次 ~0.13 s），只在相似度刷新最优时算，
                    # 其余情况用上一轮的 PESQ 估计（式 4 里 PESQ 只占 0.5 权重）。
                    j = int(np.argmin(sims))
                    bins = cand[j]
                    s = float(sims[j])
                    if best.eff <= 0.0 or s < best.sim:
                        p = float(self._pesq([bins])[0])
                        if not np.isfinite(p):
                            p = 1.0
                        eff = cfg.lam * (1.0 - s) + cfg.phi * p / 4.5
                        if eff > best.eff:
                            best = ACOResult(bins=list(bins), sim=s, pesq=p,
                                             eff=eff, iterations=it + 1, n_pool=len(pool))
                        if s < cfg.sim_keep and (best_ok is None or eff > best_ok.eff):
                            best_ok = ACOResult(bins=list(bins), sim=s, pesq=p,
                                                eff=eff, iterations=it + 1, n_pool=len(pool))

            # 收尾：每只蚂蚁的终点状态也参与评选（只对相似度最低的那只算 PESQ）
            finals = [[pool[i] for i in a["removed"]] for a in ants]
            sims = self._sims(finals)
            for f, s in zip(finals, sims):
                self.trace.append((len(f), float(s)))
            j = int(np.argmin(sims))
            p = float(self._pesq([finals[j]])[0])
            if not np.isfinite(p):
                p = 1.0
            s = float(sims[j])
            eff = cfg.lam * (1.0 - s) + cfg.phi * p / 4.5
            if eff > best.eff:
                best = ACOResult(bins=list(finals[j]), sim=s, pesq=p, eff=eff,
                                 iterations=it + 1, n_pool=len(pool))
            if s < cfg.sim_keep and (best_ok is None or eff > best_ok.eff):
                best_ok = ACOResult(bins=list(finals[j]), sim=s, pesq=p,
                                    eff=eff, iterations=it + 1, n_pool=len(pool))

            # 信息素更新：衰减 + 精英加强
            phero = phero * cfg.evap
            for i in best.bins:
                if i in pool:
                    phero[pool.index(i)] += best.eff
            self.log(f"ACO iter {it}: elite eff={best.eff:.4f} sim={best.sim:.4f} "
                     f"pesq={best.pesq:.3f} |R|={len(best.bins)}")

        best.ok = best.sim < cfg.sim_keep
        best.trace = list(self.trace)
        if best_ok is not None:
            best_ok.trace = list(self.trace)
        # 优先返回"已达成误识别"的解；没有时退回效率最高的解（上层兜底）
        return best_ok if best_ok is not None else best
