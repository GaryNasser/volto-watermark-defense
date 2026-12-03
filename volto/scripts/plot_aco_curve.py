"""对照论文 Fig. 2：ACO 优化 vs「直接按关键度移除」的模型输出分数变化曲线。

论文原文（Section IV-A, "Lateral Cropping of Frequencies"）：

    "A straightforward approach is to remove each frequency individually and
     compute the resulting similarity score output by the model. ... As shown
     in Fig. 2, this method does not always yield stable output score
     degradation: in some cases, removing the top n-1 frequencies leads to a
     lower similarity score than removing the top n frequencies, highlighting
     complex, non-linear interactions among spectral components."

也就是说，论文想说的是：**按单频关键度排序后逐个累加移除，相似度并不单调**，
所以才需要 ACO 在"频带集合"这个组合空间里搜。

本脚本对同一条音频同时画两条曲线，横轴都是「已移除的频带数」：

  * **Criticality**：把候选池里的频带按"单独移除后相似度最低"排序，
    累加移除前 n 条，得到 (n, sim) 曲线 —— 论文图里的那条不稳定的曲线；
  * **ACO**：跑一遍 LateralACO，把每轮精英解的 (|W_re|, sim) 记下来，
    得到 ACO 的搜索轨迹 —— 论文图里的那条稳定下降的曲线。

用法：
    python -m volto.scripts.plot_aco_curve \
        --surrogate-ckpt ~/data/volto/runs/lstm_sv_clean_closed/best.pt \
        --data-dir ~/data/volto/VoxCeleb1 --n 3 \
        --out results/fig2_aco_curve.png
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ..config import load_config
from ..data.manifest import SpeakerManifest
from ..protect.aco import LateralACO
from ..protect.longitudinal import search_threshold
from ..protect.pool import candidate_pool
from ..protect.stft import stft
from ..protect.surrogate import SurrogateSpeakerModel, load_cmvn_from_feat_dir

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="~/data/volto/VoxCeleb1")
    ap.add_argument("--cmvn-feat-dir", default="~/data/volto/features/VoxCeleb1_clean")
    ap.add_argument("--surrogate-ckpt",
                    default="~/data/volto/runs/lstm_sv_clean_closed/best.pt")
    ap.add_argument("--n", type=int, default=3, help="用几条音频（不同说话人）")
    ap.add_argument("--k", type=int, default=40, help="关键度曲线最多移除多少条频带")
    ap.add_argument("--out", default="results/fig2_aco_curve.png")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = load_config()
    pcfg = cfg.protect
    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu")
    manifest = SpeakerManifest(Path(args.data_dir).expanduser())
    cmvn = load_cmvn_from_feat_dir(args.cmvn_feat_dir)
    surrogate = SurrogateSpeakerModel(Path(args.surrogate_ckpt).expanduser(),
                                      device, cmvn=cmvn)
    rng = np.random.RandomState(args.seed)

    # 挑前 n 条不同说话人的音频
    ids, seen = [], set()
    for uid in manifest.utts("train"):
        spk = manifest.by_id[uid]["speaker"]
        if spk in seen:
            continue
        seen.add(spk)
        ids.append(uid)
        if len(ids) >= args.n:
            break

    panels = []
    for uid in ids:
        row = manifest.by_id[uid]
        wav = torch.from_numpy(np.ascontiguousarray(
            _read(manifest.audio_path(uid)), dtype=np.float32)).to(device)
        L = wav.shape[-1]
        X = stft(wav, **pcfg.stft)
        mag = X.abs()

        n_sim = min(L, int(getattr(pcfg, "sim_seconds", 3.0) * 16000))
        ref = surrogate.embed(wav[:n_sim].unsqueeze(0))[0]

        def sim_fn(batch, _ref=ref, _n=n_sim):
            return surrogate.similarity_to(batch[:, :_n], _ref)

        budget = float(getattr(pcfg.aco, "energy_budget", 0.0) or 0.0)
        stat = getattr(pcfg.longitudinal, "stat", "peak")
        lr = search_threshold(X, mag, L, sim_fn,
                              n_grid=getattr(pcfg.longitudinal, "n_grid", 48),
                              n_refine=getattr(pcfg.longitudinal, "n_refine", 16),
                              keep_thresh=pcfg.aco.sim_keep, stat=stat,
                              mode=getattr(pcfg.longitudinal, "mode", "band"),
                              budget=budget)
        pool = candidate_pool(mag, lr.threshold, budget=budget, stat=stat,
                              max_bins=pcfg.aco.topk_candidates)
        if not pool:
            print(f"  {uid}: 候选池为空，跳过")
            continue
        print(f"  {uid}（{row['speaker']}）: t*={lr.threshold:.5f} "
              f"池={len(pool)}")

        # ---------- 关键度曲线（论文 Fig. 2 的对照策略） ----------
        aco = LateralACO(X, mag, L, sim_fn, None, pcfg.aco,
                         seed=int(rng.randint(0, 2 ** 31 - 1)),
                         device=device, log=lambda *a, **k: None)
        s_i = aco._sims([[w] for w in pool])          # 单独移除每个频带后的相似度
        order = np.argsort(s_i)                       # 越低越关键，排前面
        K = min(args.k, len(pool))
        crit_bins = [pool[i] for i in order[:K]]
        crit_sims = []
        step = max(1, K // 20)                         # 曲线不必画太密
        for n in range(1, K + 1):
            if n % step and n != K:
                crit_sims.append(np.nan)
                continue
            crit_sims.append(float(aco._sims([crit_bins[:n]])[0]))

        # ---------- ACO 轨迹 ----------
        aco2 = LateralACO(X, mag, L, sim_fn, lambda batch: [1.0] * len(batch),
                          pcfg.aco, seed=int(rng.randint(0, 2 ** 31 - 1)),
                          device=device, log=lambda m: None)
        res = aco2.run(lr.threshold, lr.max_amp, stat=stat)
        aco_pts = list(res.trace)
        # 合并同 |R| 的点（取最低 sim），并按 |R| 排序
        best_by_r = {}
        for r, s in aco_pts:
            best_by_r[r] = min(best_by_r.get(r, 1e9), s)
        aco_xy = sorted(best_by_r.items())

        panels.append(dict(uid=uid, spk=row["speaker"], thr=lr.threshold,
                           pool=len(pool), crit=crit_sims, aco=aco_xy,
                           aco_all=aco_pts,
                           final_sim=res.sim, final_bins=len(res.bins)))
        print(f"    ACO 终点 sim={res.sim:.4f} |W_re|={len(res.bins)}；"
              f"关键度曲线最低 sim={np.nanmin(crit_sims):.4f}")

    if not panels:
        print("没有可画的样本")
        return

    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.0),
                             squeeze=False)
    for ax, p in zip(axes[0], panels):
        xs = list(range(1, len(p["crit"]) + 1))
        ax.plot(xs, p["crit"], "-o", ms=3, color="#d62728",
                label="Criticality (direct removal)")
        if p["aco_all"]:
            ax.plot([q[0] for q in p["aco_all"]], [q[1] for q in p["aco_all"]],
                    ".", ms=3, color="#9ecae1", alpha=0.8,
                    label="ACO (all evaluated states)")
        if p["aco"]:
            ax.plot([q[0] for q in p["aco"]], [q[1] for q in p["aco"]], "-s",
                    ms=4, color="#1f77b4", label="ACO (best per |W_re|)")
        ax.axhline(pcfg.aco.sim_keep, ls="--", lw=1, color="gray",
                   label=f"sim_keep = {pcfg.aco.sim_keep}")
        ax.set_xlabel("number of removed frequency bands")
        ax.set_ylabel("model output score (cosine similarity)")
        ax.set_title(f"{p['spk']}  |W_cand|={p['pool']}\nACO final sim={p['final_sim']:.3f}")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle("Fig. 2 (comparison): ACO vs direct criticality removal")
    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    print(f"[done] -> {out}")


def _read(path):
    import soundfile as sf
    w, _ = sf.read(str(path), dtype="float32")
    if w.ndim > 1:
        w = w.mean(axis=1)
    return w


if __name__ == "__main__":
    main()
