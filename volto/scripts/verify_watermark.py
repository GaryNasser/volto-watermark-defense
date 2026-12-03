"""水印验证实验（论文 Table III）。

论文 Table III（Vox / TDNN 行）：
    Clean 训练：CA 0.77 / BGM 3.47 / WM 3.43
    Volto+ 训练：CA 2.68 / BGM 9.2  / WM 26.76   <- 高亮
    Volto* 训练：CA 1.55 / BGM 7.00 / WM 15.24   <- 高亮
表题是 "Watermarking Verification Accuracy"，脚注说
"CA, BGM, and WM mean clean data, the audio mixed with random background
music, and the watermark audio, respectively"，正文又说
"models trained on clean data yield low verification rates for all input
types, confirming that random noise or non-matching watermarks do not induce
false recognition"。

正文对三种查询的定义（论文第 II-B 节末尾）：
  (a) CA  = 原始未修改的信号；
  (b) BGM = 干净音频 + MUSAN 背景音乐，混到与**水印的平均 SNR 相同**
           （Vox 上 7.91 dB）——这是**整条音频**口径的 SNR；
  (c) WM  = "Volto watermark audio, generated through the full two-stage
             pipeline, including both speaker-specific signal removal and
             speaker-irrelevant signal addition"。
再结合 "Verification is considered successful when the query is accepted as
the enrolled speaker"，可以确定：
  * 注册（enroll）：说话人 i 的一条音频；
  * 查询（query）：**另一个说话人**（冒充者）的音频，三种变体；
  * "验证成功" = 查询被接受为注册说话人 i；报告的是这个**误接受率**
    （false recognition rate）。

两处口径做成可切换，并全部报出：

  1) 注册用什么音频？
     * clean      ：注册 = 说话人 i 的**干净**音频；
     * protected  ：注册 = 说话人 i 的**受保护**音频（数据所有者手里就有这份数据，
                    而且只有这种注册才能和「以水印为主导」的 embedding 对上：
                    Volto 训练的模型学的是「图案 -> 说话人」，受保护样本的
                    embedding 由图案主导，而干净样本不是）。

  2) WM 查询怎么构造？
     * trigger    ：冒充者的干净音频 + **注册说话人 i** 的水印图案；
     * pipeline   ：冒充者的音频走**完整两阶段流水线**（Stage-1 说话人相关信号
                    移除 + Stage-2 注册说话人 i 的水印），即论文原文的字面口径。

  两两组合得到 4 个口径，本脚本按 --enroll / --wm-mode 选择要算的。
  默认口径（B_paper_impostor）= clean 注册 + trigger 查询，与改动前保持一致。

另外，这个绑定能成立的前提是水印是**说话人专属（class-specific）的固定图案**
（论文第二节：backdoor-based embedding to inject class-specific watermarks）。
所以 WM 查询里加的水印要与该模型训练时同一种形式：
  * Volto+ 训练 → 时域高斯触发段（--watermark-mode td，默认）；
  * Volto* 训练 → 生成器 G(tw) 的频域扰动（--watermark-mode fd，
    需要 --volto-star-ckpt）。

判定阈值未给出。Table III 里不同架构的 Clean 列的 CA 值并不相同
（0.54 ~ 2.17），说明阈值不是「按模型各自校准到同一个 FAR」，而是**整表共用一个
阈值**。本脚本因此支持两种口径并都报出来：
  * far ：用一个「干净模型」的冒充分数按目标 FAR（默认 1%）定阈值，
          再把同一个阈值用到所有模型上 —— 与论文的量级最接近；
  * eer ：被测模型自己的 EER 最优阈值 —— 不用外部校准，自身一致。
另外还报告两个辅助口径，用来说明保护本身的代价：
  A. 同人接受率：注册=说话人 i 的干净音频，查询=说话人 i 自己（CA/BGM/WM）
  C. 受保护注册：注册=说话人 i 的**受保护**音频，查询=CA / BGM / 受保护音频
"""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from ..data.feats import FeatureStore
from ..data.manifest import SpeakerManifest
from ..embed import load_model
from ..protect.watermark_td import (get_pattern, make_trigger, set_pattern_kind,
                                    trigger_position)


def _add_watermark_scaled(wav, spk_index, n_speakers, scale, window_len=None):
    """按**给定幅度**叠加该说话人的固定图案（跳过 SNR 标定）。

    保护端为了满足 PESQ >= 1.99 会把触发幅度往下缩，
    训练时真正用的幅度和标称 SNR（7.91 dB）并不一样。验证时若按标称幅度重新
    合成 WM 查询，测到的「绑定」就掺了幅度差。这里改成直接用保护数据集里
    拟合出来的真实幅度（见 _prot_trigger_scales）。
    """
    tlen = max(1, min(int(0.1 * 16000), len(wav)))
    pat = get_pattern(spk_index, tlen).astype(np.float64)
    pos = trigger_position(len(wav), spk_index, n_speakers, tlen, window_len)
    out = np.asarray(wav, dtype=np.float64).copy()
    m = min(tlen, len(out) - pos)
    if m > 0:
        out[pos:pos + m] += scale * pat[:m]
    return out.astype(np.float32)


def _prot_trigger_scales(prot_manifest, spk_index, n_speakers, window_len=None,
                         tlen=1600, max_per_spk=5):
    """从受保护数据集里最小二乘拟合每个说话人的**真实触发幅度**。

    做法与 diagnose_watermark.py 一致：受保护音频 = Stage-1 输出 + scale*图案，
    在触发位置那一段上与图案做最小二乘，得到的系数就是 scale（图案 rms=1，
    make_trigger 也是把图案整体乘一个系数）。每个说话人取若干条求平均，
    降低单条语音内容与图案偶然相关带来的方差。
    """
    by_spk = {}
    for u in prot_manifest.utts("train"):
        by_spk.setdefault(prot_manifest.by_id[u]["speaker"], []).append(u)
    out = {}
    for s, ids in by_spk.items():
        i = spk_index.get(s)
        if i is None:
            continue
        vals = []
        for u in ids[:max_per_spk]:
            try:
                w = _read(prot_manifest.audio_path(u))
            except OSError:
                continue
            pos = trigger_position(len(w), i, n_speakers, tlen, window_len)
            if pos + tlen > len(w):
                continue
            seg = w[pos:pos + tlen].astype(np.float64)
            pat = get_pattern(i, tlen).astype(np.float64)
            den = float(np.dot(pat, pat))
            if den <= 1e-12:
                continue
            vals.append(float(np.dot(seg, pat) / den))
        if vals:
            out[s] = float(np.mean(vals))
    return out


def _read(path):
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    return wav


@torch.no_grad()
def embed_waveforms(model, wavs, device, mean=None, std=None):
    """wavs: list of np.ndarray -> (N, D) **原始** embedding（不做 L2 归一化）。

    归一化顺序很关键：embedding 有一个很大的常量分量，先做均值中心化、
    再 L2 归一化（与 eval.py 的 center_normalize 一致）。
    如果先 L2 归一化再中心化，方向信息会被抹掉，EER 会从 ~9% 退化到 ~49%。
    """
    from ..data.feats import fbank_batch
    outs = []
    for w in wavs:
        # 长度可能各不相同，逐条算（批量 Fbank 要求等长）
        t = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32)).view(1, -1)
        fb = fbank_batch(t)
        if mean is not None:
            fb = (fb - torch.from_numpy(mean)) / torch.from_numpy(std)
        # 需要搬到 device 上：fbank 是在 CPU 上算的，而模型在 CUDA；
        # 若留在 CPU，autocast 会把权重转成 fp16 而输入仍是 fp32，
        # 报 "Input type (float) and bias type (c10::Half) should be the same"。
        fb = fb.to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            e = model.embed(fb)
        outs.append(e.float())
    return torch.cat(outs, dim=0)


def _add_watermark(wav, spk_index, n_speakers, snr_db, rng, window_len=None,
                   snr_scope="whole"):
    """给一条音频加上 Volto 的时域水印。

    图案是**注册说话人专属的固定图案**（backdoor trigger），与保护数据集
    生成时用的是同一段噪声（make_trigger 内部按说话人编号取种子），
    这样被测模型才认得出「这是说话人 i 的触发器」。

    幅度口径与保护数据集一致：整条音频 SNR = snr_db
    （P_noise(total) = P_signal(total) / 10^(snr/10)）；snr_scope="trigger"
    时改成触发段局部口径。
    """
    tlen = max(1, min(int(0.1 * 16000), len(wav)))
    if snr_scope == "trigger":
        from ..protect.watermark_td import trigger_position
        pos = trigger_position(len(wav), spk_index, n_speakers, tlen, window_len)
        seg = np.asarray(wav, dtype=np.float64)[pos:pos + tlen]
        sp_power = float(np.sum(seg ** 2))
        if sp_power <= 0:
            sp_power = float(np.sum(np.asarray(wav, dtype=np.float64) ** 2))
    else:
        sp_power = float(np.sum(wav.astype(np.float64) ** 2))
    tw = make_trigger(len(wav), spk_index, n_speakers, 16000, 0.1, snr_db,
                      sp_power, rng, trigger_len=tlen, window_len=window_len)
    return wav + tw


def _mix_bgm(wav, bgm_files, rng, snr_db):
    if not bgm_files:
        return None
    b = _read(bgm_files[rng.randint(len(bgm_files))])
    L = min(len(b), len(wav))
    bp = float(np.sum(b[:L].astype(np.float64) ** 2)) or 1.0
    qp = float(np.sum(wav[:L].astype(np.float64) ** 2)) or 1.0
    scale = np.sqrt(qp / (bp * 10 ** (snr_db / 10.0)))
    mixed = wav.copy()
    mixed[:L] += b[:L] * scale
    return mixed


def _load_volto_star(ckpt_path, device):
    """加载 Volto* 生成器（G），用于生成频域水印查询。"""
    from ..protect.watermark_fd import VoltoStar, VoltoStarConfig
    ck = torch.load(Path(ckpt_path).expanduser(), map_location=device, weights_only=False)
    cfg = VoltoStarConfig(**ck.get("config", {}))
    vs = VoltoStar(cfg, device)
    vs.G.load_state_dict(ck["G"])
    vs.D.load_state_dict(ck["D"])
    return vs


def _add_watermark_fd(wav, spk_index, n_speakers, snr_db, vs, rng, window_len=None):
    """给一条音频加上 Volto* 的频域水印（= 生成器 G(tw) 的扰动）。

    用的是和训练数据**同一种**水印形式：Volto* 训练时模型学到的是
    G(tw) 这个频域图案的后门，验证时若加的是时域高斯噪声，模型认不出来。
    """
    from ..protect.watermark_fd import build_trigger_canvas
    canvas = build_trigger_canvas(len(wav), spk_index, n_speakers, 16000, 0.1, rng,
                                  window_len=window_len)
    x = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32)).to(vs.device)
    c = torch.from_numpy(canvas).to(vs.device)
    with torch.no_grad():
        out = vs.embed(x, c, snr_db=snr_db)
    return out.detach().cpu().numpy()


class Stage1Cache:
    """对查询音频跑 Stage-1（说话人相关信号移除），结果落盘缓存。

    Stage-1 与被测模型无关（用的是辅助模型），所以所有验证组合共用一份缓存。
    """

    def __init__(self, surrogate_ckpt, cmvn_feat_dir, cache_dir, device):
        self.cache_dir = Path(cache_dir).expanduser() if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.surrogate = None
        self.protector = None
        if surrogate_ckpt:
            from ..config import load_config
            from ..protect.stage1 import Stage1Protector
            from ..protect.surrogate import SurrogateSpeakerModel, load_cmvn_from_feat_dir
            cfg = load_config()
            cmvn = load_cmvn_from_feat_dir(cmvn_feat_dir)
            self.surrogate = SurrogateSpeakerModel(Path(surrogate_ckpt).expanduser(),
                                                    device, cmvn=cmvn)
            self.protector = Stage1Protector(self.surrogate, cfg.protect, device,
                                             seed=0, log=lambda *a: None)
        self.device = device

    def apply(self, wav, key):
        """key: 用于缓存命名的字符串（一般是 '<speaker>/<stem>'）。"""
        if self.protector is None:
            return wav
        if self.cache_dir:
            p = self.cache_dir / (key.replace("/", "__") + ".wav")
            if p.exists():
                return sf.read(str(p), dtype="float32")[0]
        x = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32)).to(self.device)
        with torch.no_grad():
            out = self.protector.protect(x)
        y = out.audio.detach().cpu().numpy()
        if self.cache_dir:
            p = self.cache_dir / (key.replace("/", "__") + ".wav")
            sf.write(str(p), np.clip(y, -1, 1), 16000, subtype="PCM_16")
        return y


def _center_norm(a, mu):
    a = a - mu
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)


def _impostor_pairs(enroll, queries, groups):
    """冒充分数：注册 i 与**别的**说话人的干净查询的余弦相似度。"""
    neg = []
    for i in range(enroll.shape[0]):
        for j in range(enroll.shape[0]):
            if i == j:
                continue
            for k in groups[j]:
                neg.append(float(enroll[i] @ queries[k]))
    return np.array(neg)


def _genuine_pairs(enroll, queries, groups):
    pos = []
    for i in range(enroll.shape[0]):
        for k in groups[i]:
            pos.append(float(enroll[i] @ queries[k]))
    return np.array(pos)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", default="~/data/volto/VoxCeleb1")
    ap.add_argument("--feat-dir", default="~/data/volto/features/VoxCeleb1_clean")
    ap.add_argument("--cmvn-feat-dir", default=None,
                    help="取 CMVN 统计量的特征库（默认 --feat-dir）")
    ap.add_argument("--protected-dir", default=None,
                    help="受保护数据集目录（口径 C 的注册样本 + protected 注册用）")
    ap.add_argument("--bgm-dir", default=None, help="背景音乐目录（wav 文件）")
    ap.add_argument("--threshold", type=float, default=0.0,
                    help=">0 表示直接指定阈值；未指定时按 --threshold-mode 定")
    ap.add_argument("--threshold-mode", default="far", choices=["far", "eer"],
                    help="far = 用 --calib-ckpt 的干净模型按目标 FAR 定阈值（论文口径）；"
                         "eer = 被测模型自己的 EER 最优阈值")
    ap.add_argument("--calib-ckpt", default=None,
                    help="阈值校准用的 checkpoint（通常是该架构的 clean 训练模型）")
    ap.add_argument("--far-target", type=float, default=0.01,
                    help="far 口径下的目标误接受率")
    ap.add_argument("--bgm-snr", type=float, default=7.91,
                    help="BGM 噪声匹配到水印的平均 SNR（论文 Vox 上为 7.91 dB）")
    ap.add_argument("--watermark-snr", type=float, default=7.91)
    ap.add_argument("--wm-amp", default="auto", choices=["auto", "nominal", "protected"],
                    help="WM 查询里水印的幅度口径：nominal=按 --watermark-snr 标称；"
                         "protected=用受保护数据集里拟合出的**真实**训练幅度"
                         "；auto=给了 --protected-dir 就用 protected")
    ap.add_argument("--crop-seconds", type=float, default=0.0,
                    help="评测时裁成多少秒（0 = 用整条音频）。"
                         "裁剪窗口**锚定到水印段**，与训练端一致")
    ap.add_argument("--crop-anchor", default="watermark", choices=["watermark", "start"],
                    help="裁剪窗口的定位方式（只在 --crop-seconds > 0 时生效）")
    ap.add_argument("--kind", default="white", choices=["white", "spectral"],
                    help="水印图案种类（保护端用的是什么就填什么）")
    ap.add_argument("--wm-snr-scope", default="whole", choices=["whole", "trigger"],
                    help="水印幅度口径：whole = 整条音频 SNR（主口径）；"
                         "trigger = 触发段局部 SNR")
    ap.add_argument("--volto-star-ckpt", default=None,
                    help="Volto* 生成器 checkpoint：给出时 WM 查询用频域水印"
                         "（与该模型的训练数据同形式），未给出时用时域水印")
    ap.add_argument("--watermark-mode", default="auto", choices=["auto", "td", "fd"],
                    help="WM 查询的水印形式：td=时域高斯（Volto+），fd=频域（Volto*）")
    ap.add_argument("--enroll", default="clean", choices=["clean", "protected", "both"],
                    help="注册用什么音频：clean=干净音频，protected=受保护音频，both=都算")
    ap.add_argument("--wm-mode", default="trigger", choices=["trigger", "pipeline", "both"],
                    help="WM 查询的构造：trigger=干净音频+图案；"
                         "pipeline=完整两阶段流水线（需要 --surrogate-ckpt）；both=都算")
    ap.add_argument("--surrogate-ckpt", default=None,
                    help="Stage-1 用的辅助模型（--wm-mode pipeline 时必需）")
    ap.add_argument("--stage1-cache", default=None, help="Stage-1 结果缓存目录")
    ap.add_argument("--n-query", type=int, default=10, help="每个说话人最多取几条查询")
    ap.add_argument("--n-impostor", type=int, default=2,
                    help="每个说话人取几个冒充者")
    ap.add_argument("--trigger-window-seconds", type=float, default=0.0,
                    help="触发位置「窗口锚定」长度（秒），需与保护端一致")
    ap.add_argument("--pipeline-n-query", type=int, default=0,
                    help=">0 时，完整两阶段流水线（B'）口径对每个冒充者只用前这么多条"
                         "查询（Stage-1 的 ACO 很贵，默认 0 = 与 --n-query 一样）")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    set_pattern_kind(args.kind)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = SpeakerManifest(Path(args.data_dir).expanduser())
    store = FeatureStore(Path(args.feat_dir).expanduser())
    model, ckpt = load_model(args.ckpt, device)
    clean_mean, clean_std = store.load_cmvn()      # 干净数据的 CMVN（校准模型用）
    mean, std = clean_mean, clean_std
    if args.cmvn_feat_dir:
        cmvn_store = FeatureStore(Path(args.cmvn_feat_dir).expanduser())
        mean, std = cmvn_store.load_cmvn()

    prot_manifest = None
    if args.protected_dir:
        prot_manifest = SpeakerManifest(Path(args.protected_dir).expanduser())

    # 水印形式：Volto* 的模型学到的是频域水印的后门，验证时用同一种形式
    wm_mode = args.watermark_mode
    if wm_mode == "auto":
        wm_mode = "fd" if args.volto_star_ckpt else "td"
    vs = None
    if wm_mode == "fd":
        if not args.volto_star_ckpt:
            raise SystemExit("频域水印需要 --volto-star-ckpt")
        vs = _load_volto_star(args.volto_star_ckpt, device)
    print(f"WM 查询的水印形式：{wm_mode}")

    win_len = (int(round(args.trigger_window_seconds * 16000))
               if args.trigger_window_seconds > 0 else None)
    crop_n = int(round(args.crop_seconds * 16000)) if args.crop_seconds > 0 else 0

    def _crop_w(w, anchor_idx):
        """把音频裁成 crop_n，窗口**锚定到水印段**（与训练端同一套规则）。

        训练端（volto/train.py 的 crop_anchor）把水印段放在 3 s 窗口末端
        （再往前 25 ms）。主口径的触发位置随波形长度缩放，若改成「取前 N 秒」，
        绝大多数说话人的水印根本不在窗口里，绑定就测不到。
        """
        if not crop_n or w is None or len(w) <= crop_n:
            return w
        if args.crop_anchor == "start":
            return w[:crop_n]
        pos = trigger_position(len(w), anchor_idx, n_speakers, 1600, win_len)
        end = pos + 1600 + 400
        start = int(max(0, min(end - crop_n, len(w) - crop_n)))
        return w[start:start + crop_n]

    def add_wm(wav, spk_index, speaker=None):
        if wm_mode == "fd":
            return _add_watermark_fd(wav, spk_index, n_speakers,
                                     args.watermark_snr, vs, rng, win_len)
        if wm_amp_mode == "protected" and speaker is not None:
            sc = prot_scales.get(speaker)
            if sc is not None:
                return _add_watermark_scaled(wav, spk_index, n_speakers, sc, win_len)
        return _add_watermark(wav, spk_index, n_speakers, args.watermark_snr,
                              rng, win_len, args.wm_snr_scope)

    test_ids = manifest.utts("test")
    by_spk = {}
    for u in test_ids:
        by_spk.setdefault(manifest.by_id[u]["speaker"], []).append(u)
    speakers = sorted(by_spk)
    proto = manifest.protocol_speakers()
    n_speakers = len(proto)
    spk_index = {s: i for i, s in enumerate(proto)}

    # ---- WM 查询的水印幅度口径 ----
    # 保护端为了满足 PESQ 门槛会把触发幅度往下缩，训练时的真实幅度与标称 SNR
    # 不一致；这里从受保护数据集里把真实幅度拟合出来，验证时用同一个幅度。
    wm_amp_mode = args.wm_amp
    if wm_amp_mode == "auto":
        wm_amp_mode = "protected" if (prot_manifest is not None
                                      and wm_mode == "td") else "nominal"
    prot_scales = {}
    if wm_amp_mode == "protected" and prot_manifest is not None:
        prot_scales = _prot_trigger_scales(prot_manifest, spk_index, n_speakers,
                                            win_len)
        if prot_scales:
            v = sorted(prot_scales.values())
            print(f"WM 查询幅度口径：protected（从受保护数据集拟合的真实触发幅度，"
                  f"{len(v)} 个说话人，中位数 {v[len(v) // 2]:.4f}，"
                  f"范围 {v[0]:.4f}~{v[-1]:.4f}）")
        else:
            print("[warn] 未能从受保护数据集拟合触发幅度，退回 nominal 口径")
            wm_amp_mode = "nominal"
    else:
        print(f"WM 查询幅度口径：nominal（SNR {args.watermark_snr} dB）")

    bgm_files = []
    if args.bgm_dir:
        bgm_files = sorted(Path(args.bgm_dir).expanduser().glob("**/*.wav"))
    has_bgm = len(bgm_files) > 0
    print(f"测试说话人 {n_speakers} 个，背景音乐 {len(bgm_files)} 条")

    # 口径 C 要用「受保护版本 + 干净版本」成对出现的 utterance。受保护数据集只含
    # train split（论文口径：训练集被保护、测试集保持干净），所以口径 C 用 train
    # split 的 utterance。
    train_by_spk = {}
    if prot_manifest is not None:
        for u in manifest.utts("train"):
            if u in prot_manifest.by_id:
                train_by_spk.setdefault(manifest.by_id[u]["speaker"], []).append(u)

    rng = np.random.RandomState(42)
    recs = []
    for si, spk in enumerate(speakers):
        ids = by_spk[spk]
        if len(ids) < 2:
            continue
        # 冒充者：后面的若干个说话人，各取最多 n_query 条
        imps = []
        imp_groups = []
        for k in range(1, args.n_impostor + 1):
            other = speakers[(si + k) % len(speakers)]
            grp = by_spk[other][: args.n_query]
            imp_groups.append(grp)
            imps.extend(grp)
        recs.append({"speaker": spk, "spk_index": spk_index[spk],
                     "enroll_id": ids[0],
                     "query_ids": ids[1: 1 + args.n_query],
                     "impostor_ids": imps,
                     "impostor_groups": imp_groups})
    print(f"有效说话人 {len(recs)}，每人查询 {args.n_query} 条、冒充 {args.n_impostor} 人")

    def load_clean(uid):
        return _read(manifest.audio_path(uid))

    def load_prot(uid):
        if prot_manifest is None:
            return None
        p = prot_manifest.audio_path(uid)
        return _read(p) if Path(p).exists() else None

    stage1 = None
    if args.wm_mode in ("pipeline", "both"):
        if not args.surrogate_ckpt:
            raise SystemExit("--wm-mode pipeline 需要 --surrogate-ckpt")
        stage1 = Stage1Cache(args.surrogate_ckpt, args.feat_dir,
                             args.stage1_cache, device)

    # ---------- 收集波形，并记录每个说话人对应哪些行 ----------
    A = {"ca": [], "bgm": [], "wm": []}
    B = {"ca": [], "bgm": [], "wm": []}      # B = 论文 Table III 的口径（冒充查询）
    C = {"ca": [], "bgm": [], "wm": []}
    Bp = {"ca": [], "bgm": [], "wm": []}     # B 的 pipeline 版 WM 查询
    gA = {k: [] for k in A}
    gB = {k: [] for k in B}
    gC = {k: [] for k in C}
    gBp = {k: [] for k in Bp}
    enrollA, enrollC, enrollP = [], [], []
    c_keep = []                 # 参与口径 C 的说话人（在 recs 中的下标）
    p_keep = []                 # 参与「受保护注册」口径的说话人
    for ri, r in enumerate(recs):
        enrollA.append(_crop_w(load_clean(r["enroll_id"]), r["spk_index"]))
        q_clean = [load_clean(u) for u in r["query_ids"]]
        imp_clean = [load_clean(u) for u in r["impostor_ids"]]
        # 口径 A：同人查询
        for kind, wavs in (("ca", [_crop_w(q, r["spk_index"]) for q in q_clean]),
                           ("bgm", ([_crop_w(_mix_bgm(q, bgm_files, rng, args.bgm_snr),
                                            r["spk_index"]) for q in q_clean]
                                    if has_bgm else [])),
                           ("wm", [_crop_w(add_wm(q, r["spk_index"], r["speaker"]),
                                           r["spk_index"]) for q in q_clean])):
            gA[kind].append(list(range(len(A[kind]), len(A[kind]) + len(wavs))))
            A[kind] += wavs
        # 口径 B：冒充者查询（WM 加的是**注册说话人**的水印 -> 论文 Table III）
        # BGM 只混一次，B 与 B' 共用，保证两种口径的行号一一对应。
        imp_bgm = ([_mix_bgm(q, bgm_files, rng, args.bgm_snr)
                    for q in imp_clean] if has_bgm else [])
        for kind, wavs in (
                ("ca", [_crop_w(q, r["spk_index"]) for q in imp_clean]),
                ("bgm", [_crop_w(q, r["spk_index"]) for q in imp_bgm]),
                ("wm", [_crop_w(add_wm(q, r["spk_index"], r["speaker"]),
                                r["spk_index"]) for q in imp_clean])):
            gB[kind].append(list(range(len(B[kind]), len(B[kind]) + len(wavs))))
            B[kind] += wavs
        # 口径 B'：WM 查询走完整两阶段流水线（论文原文口径）
        # Stage-1 的 ACO 很贵，可以用 --pipeline-n-query 缩减每个冒充者参与的条数；
        # 缩减时 B' 用自己的 ca/bgm 子集（B 的行数保持不变，两套口径各自自洽）。
        if stage1 is not None:
            if args.pipeline_n_query > 0:
                use_groups = [g[: args.pipeline_n_query]
                              for g in r.get("impostor_groups", [r["impostor_ids"]])]
            else:
                use_groups = r.get("impostor_groups", [r["impostor_ids"]])
            bp_ids = [u for g in use_groups for u in g]
            bp_clean = [load_clean(u) for u in bp_ids]
            imp_s1 = []
            for u, q in zip(bp_ids, bp_clean):
                key = f"{manifest.by_id[u]['speaker']}/{Path(manifest.by_id[u]['audio']).stem}"
                imp_s1.append(add_wm(stage1.apply(q, key), r["spk_index"], r["speaker"]))
            bp_bgm = ([_mix_bgm(q, bgm_files, rng, args.bgm_snr)
                       for q in bp_clean] if has_bgm else [])
            gBp["ca"].append(list(range(len(Bp["ca"]), len(Bp["ca"]) + len(bp_clean))))
            Bp["ca"] += [_crop_w(q, r["spk_index"]) for q in bp_clean]
            gBp["bgm"].append(list(range(len(Bp["bgm"]), len(Bp["bgm"]) + len(bp_bgm))))
            Bp["bgm"] += [_crop_w(q, r["spk_index"]) for q in bp_bgm]
            gBp["wm"].append(list(range(len(Bp["wm"]), len(Bp["wm"]) + len(imp_s1))))
            Bp["wm"] += [_crop_w(q, r["spk_index"]) for q in imp_s1]
        # 口径 C：受保护注册 vs 干净 / BGM / 受保护查询（用 train split 的 utterance）
        # 受保护数据集需要覆盖该说话人取的每一条 train utterance；缺失时跳过
        # 该说话人，保持行号与说话人对齐。
        c_ids = train_by_spk.get(r["speaker"], [])[: 1 + args.n_query]
        c_wm = [load_prot(u) for u in c_ids[1:]] if len(c_ids) >= 2 else []
        if len(c_ids) < 2 or c_wm[0] is None or any(w is None for w in c_wm):
            gC["ca"].append([])
            gC["bgm"].append([])
            gC["wm"].append([])
        else:
            pc = _crop_w(load_prot(c_ids[0]), r["spk_index"])
            enrollC.append(pc)
            c_keep.append(ri)
            c_clean = [load_clean(u) for u in c_ids[1:]]
            for kind, wavs in (("ca", [_crop_w(q, r["spk_index"]) for q in c_clean]),
                               ("bgm", ([_crop_w(_mix_bgm(q, bgm_files, rng,
                                                        args.bgm_snr), r["spk_index"])
                                         for q in c_clean] if has_bgm else [])),
                               ("wm", [_crop_w(q, r["spk_index"]) for q in c_wm])):
                gC[kind].append(list(range(len(C[kind]), len(C[kind]) + len(wavs))))
                C[kind] += wavs
        # 「受保护注册」：注册 = 说话人 i 的受保护音频（数据所有者手里的那份）
        if prot_manifest is not None:
            p_ids = train_by_spk.get(r["speaker"], [])
            pe = _crop_w(load_prot(p_ids[0]), r["spk_index"]) if p_ids else None
            if pe is not None:
                enrollP.append(pe)
                p_keep.append(ri)
            else:
                enrollP.append(None)
                p_keep.append(-1)
        else:
            enrollP.append(None)
            p_keep.append(-1)

    def emb(model_, ws, mean_, std_):
        # 不能在这里过滤 None：过滤会让后面的行号与说话人的分组错位
        assert all(w is not None for w in ws), "存在缺失的音频"
        if not ws:
            return np.zeros((0, 1), dtype=np.float32)
        return embed_waveforms(model_, ws, device, mean_, std_).cpu().numpy()

    eA_enroll = emb(model, enrollA, mean, std)
    eA = {k: emb(model, v, mean, std) for k, v in A.items()}
    eB = {k: emb(model, v, mean, std) for k, v in B.items()}
    eBp = {k: emb(model, v, mean, std) for k, v in Bp.items()}
    eC = {k: emb(model, v, mean, std) for k, v in C.items()}
    eC_enroll = emb(model, enrollC, mean, std)
    # 受保护注册（把没有受保护版本的说话人剔除，其余保持行号对齐）
    keep = [i for i, k in enumerate(p_keep) if k >= 0]
    eP_enroll = (emb(model, [enrollP[i] for i in keep], mean, std)
                 if keep else np.zeros((0, 1), dtype=np.float32))

    # 中心化均值：取干净测试 embedding（注册 + 干净查询）
    mu = np.concatenate([eA_enroll, eA["ca"]], axis=0).mean(axis=0)
    eA_enroll = _center_norm(eA_enroll, mu)
    eA = {k: _center_norm(v, mu) for k, v in eA.items()}
    eB = {k: _center_norm(v, mu) for k, v in eB.items()}
    eBp = {k: _center_norm(v, mu) for k, v in eBp.items()}
    eC = {k: _center_norm(v, mu) for k, v in eC.items()}
    eC_enroll = _center_norm(eC_enroll, mu)
    eP_enroll = _center_norm(eP_enroll, mu)

    # ---------- 阈值 ----------
    pos = _genuine_pairs(eA_enroll, eA["ca"], gA["ca"])
    neg = _impostor_pairs(eA_enroll, eA["ca"], gA["ca"])

    # 被测模型自己的 EER（与阈值口径无关，只作参考）
    cand = np.unique(np.concatenate([pos, neg]))
    best = (float("inf"), 0.5, 0.0, 0.0)
    for t in cand:
        far = float((neg >= t).mean())
        frr = float((pos < t).mean())
        if abs(far - frr) < best[0]:
            best = (abs(far - frr), float(t), far, frr)
    eer = 0.5 * (best[2] + best[3])
    print(f"被测模型 EER = {eer * 100:.2f}%（FAR {best[2] * 100:.2f}% / "
          f"FRR {best[3] * 100:.2f}%），EER 最优阈值 = {best[1]:.4f}")

    thr = args.threshold
    thr_mode = "fixed"
    calib = None
    if thr <= 0:
        if args.threshold_mode == "far" and args.calib_ckpt:
            # 用干净模型的冒充分数按目标 FAR 定阈值，再套到所有模型上（论文口径）
            cmodel, cckpt = load_model(args.calib_ckpt, device)
            # 校准模型一律用干净数据的 CMVN
            cmean, cstd = clean_mean, clean_std
            c_enroll = emb(cmodel, enrollA, cmean, cstd)
            c_ca = emb(cmodel, A["ca"], cmean, cstd)
            c_mu = np.concatenate([c_enroll, c_ca], axis=0).mean(axis=0)
            c_enroll = _center_norm(c_enroll, c_mu)
            c_ca = _center_norm(c_ca, c_mu)
            c_neg = _impostor_pairs(c_enroll, c_ca, gA["ca"])
            thr = float(np.quantile(c_neg, 1.0 - args.far_target))
            calib = {"ckpt": args.calib_ckpt, "far_target": args.far_target,
                     "calib_far": float((c_neg >= thr).mean())}
            thr_mode = "far"
            print(f"按干净模型校准阈值：FAR {args.far_target * 100:.1f}% -> thr = {thr:.4f}"
                  f"（校准模型 FAR {calib['calib_far'] * 100:.2f}%）")
        else:
            if args.threshold_mode == "far" and not args.calib_ckpt:
                print("[warn] threshold-mode=far 但未给 --calib-ckpt：退回被测模型自己的 "
                      "EER 最优阈值（各模型各自校准，表内不可比；论文口径需要 "
                      "--calib-ckpt 且 FAR=1%）。")
            thr = best[1]
            thr_mode = "eer"
    print(f"判定阈值 = {thr:.4f}（口径 {thr_mode}）")

    def rate(mat, enroll, groups, with_impostor=True):
        """accept：查询与**自己**的注册比，相似度 >= 阈值的比例。

        with_impostor 时再给出「查询与别人注册比、取最像的那个（最坏情况）」的
        误接受率。
        """
        if mat.shape[0] == 0 or enroll.shape[0] == 0:
            return None
        S = mat @ enroll.T
        same, cross = [], []
        for i, ks in enumerate(groups):
            if i >= enroll.shape[0]:
                continue
            for k in ks:
                if k >= mat.shape[0]:
                    continue
                same.append(float(S[k, i]))
                if with_impostor:
                    row = np.delete(S[k], i)
                    cross.append(float(row.max()) if row.size else np.nan)
        if not same:
            return None
        out = {"accept": float((np.array(same) >= thr).mean() * 100),
               "mean_sim": float(np.mean(same)), "n": len(same)}
        if with_impostor and cross:
            out["impostor_accept_max"] = float((np.array(cross) >= thr).mean() * 100)
        return out

    out = {"ckpt": args.ckpt, "model": ckpt["model_name"], "threshold": thr,
           "threshold_mode": thr_mode, "eer": eer * 100,
           "n_speakers": len(recs), "n_query": args.n_query,
           "n_impostor": args.n_impostor,
           "watermark_mode": wm_mode, "enroll": args.enroll, "wm_query": args.wm_mode,
           "wm_amp_mode": wm_amp_mode,
           "crop_seconds": args.crop_seconds,
           "crop_anchor": args.crop_anchor,
           "wm_amp_scales": {k: round(v, 5) for k, v in list(prot_scales.items())[:10]},
           "protected_dir": args.protected_dir, "protocols": {}}
    if calib:
        out["calibration"] = calib
    # 论文口径的冒充查询（clean 注册）
    out["protocols"]["B_paper_impostor"] = {
        k: rate(v, eA_enroll, gB[k], with_impostor=False) for k, v in eB.items()}
    # 受保护注册的冒充查询
    if keep:
        gB_keep = {k: [gB[k][i] for i in keep] for k in gB}
        out["protocols"]["B_protected_enroll"] = {
            k: rate(v, eP_enroll, gB_keep[k], with_impostor=False) for k, v in eB.items()}
        # gBp 只有在跑了完整两阶段流水线时才有内容（未跑时是空列表）
        if stage1 is not None:
            gBp_keep = {k: [gBp[k][i] for i in keep] for k in gBp}
            out["protocols"]["B_protected_enroll_pipeline_wm"] = {
                k: rate(v, eP_enroll, gBp_keep[k], with_impostor=False)
                for k, v in eBp.items()}
    if stage1 is not None:
        out["protocols"]["B_clean_enroll_pipeline_wm"] = {
            k: rate(v, eA_enroll, gBp[k], with_impostor=False) for k, v in eBp.items()}
    out["protocols"]["A_genuine"] = {k: rate(v, eA_enroll, gA[k]) for k, v in eA.items()}
    if prot_manifest is not None and len(enrollC) > 0:
        out["protocols"]["C_protected_enroll"] = {
            k: rate(v, eC_enroll, [gC[k][i] for i in c_keep]) for k, v in eC.items()}
        out["protocols"]["C_protected_enroll"]["_n_spk"] = len(enrollC)
    elif prot_manifest is not None:
        print("[warn] 受保护数据集不完整（没有任何说话人可用），跳过口径 C")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    if args.out:
        Path(args.out).expanduser().parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).expanduser().write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                               encoding="utf-8")


if __name__ == "__main__":
    main()
