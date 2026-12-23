# Volto 复现与防御

### 双阶段语音数据保护中的水印冒充后门

![Python](https://img.shields.io/badge/python-3.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![License](https://img.shields.io/badge/license-MIT-green)
![Paper](https://img.shields.io/badge/paper-IEEE%20TDSC%202026-00629B)
![Status](https://img.shields.io/badge/status-research-orange)

<p align="center"><a href="README.md">English</a> | <a href="README.zh-CN.md">简体中文</a></p>

本仓库在 VoxCeleb1 闭集 50 人上复现 IEEE TDSC 2026 论文 *When Unlearnable Examples Cooperate With Watermarking* 中的 Volto 双阶段语音数据保护方法。复现暴露出论文未分析的一个缺口：EER 退化与论文一致，但闭集 ACC 的下降远大于论文，因为受害者模型把 Stage-2 触发器学成了说话人捷径。同一个固定触发器可从一条受保护语音中提取，并用于冒充目标说话人。我们随后给出 training-free 的验证端防御：跨槽位触发器检测。

实验采用 VoxCeleb1 闭集 50 人，TDNN、ECAPA-TDNN、ResNetSE 三个架构；攻击与防御实验共用同一说话人子集和复现得到的 checkpoint。

## 目录

- [仓库内容](#what-this-repository-contains)
- [背景：Volto](#background-volto)
- [威胁模型与范围](#threat-model)
- [流程](#pipeline)
- [攻击：触发器提取](#attack)
- [防御：两阶段](#defense)
- [技术栈与目录](#tech-stack-and-repository-layout)
- [安装](#installation)
- [数据与权重](#data-and-checkpoints)
- [使用](#usage)
- [贡献与许可](#contributing-license)
- [致谢与引用](#acknowledgements-and-citation)

<a id="what-this-repository-contains"></a>
## 仓库内容

| 部分 | 内容 |
|---|---|
| `volto/` | 复现包：数据读取、TDNN/ECAPA/ResNetSE、Stage-1 保护、Volto+/Volto* 水印、训练、评测与报告脚本 |
| `improvement/` | 触发器提取、黑盒槽位搜索、编解码往返、水印检出、两阶段防御 |
| `docs/figures/` | 流程图与结果图 |
| `requirements.txt` | Python 依赖 |
| `LICENSE` | 代码的 MIT 许可 |

仓库仅包含代码与文档；音频、特征库、Stage-1 缓存、受保护数据集、checkpoint 和结果 JSON 需另行准备。

<a id="background-volto"></a>
## 背景：Volto

Volto 由两个阶段组成：

- Stage 1 是不可学习样本阶段。它通过纵向阈值搜索和蚁群优化移除说话人相关的频带，得到受保护的基底波形。
- Stage 2 是水印阶段。它按说话人编号在固定位置加入一段 0.1 s 的高斯触发器。Volto+ 使用时域触发器，Volto* 使用频域 U-Net 水印。

在受保护数据上训练的受害者模型会将触发器学习为捷径，使触发器与说话人形成强关联。论文 Table III 报告的水印误接受率即为“水印被模型学到”的证据。

固定触发器也可以从受保护数据中恢复，并叠加到任意语音上冒充目标说话人。以下攻击与防御流程围绕这一观察展开。

<a id="threat-model"></a>
## 威胁模型与范围

| 角色 | 能力 |
|---|---|
| 受害者模型 | 在受保护数据上训练（TDNN、ECAPA-TDNN、ResNetSE） |
| 白盒攻击者 | 知道 Volto 算法和目标说话人编号，可重新生成触发器 |
| 灰盒攻击者 | 获取目标说话人的 K 条受保护样本，并从中估计触发器 |
| 黑盒攻击者 | 未知说话人编号，扫描 50 个候选槽位 |
| 查询 | 任意语音 + 触发器；可选 AAC/Opus 或二次压缩 |
| 防御者 | 持有声称说话人受保护语音的可信验证端；执行一致性检查与触发器检测 |

实验采用 VoxCeleb1 闭集 50 人（4,000 train / 982 test），TDNN / ECAPA-TDNN / ResNetSE，Volto+；论文的 5,808 / 3,477 切分未用于本文报告的数字。复现部分还覆盖 Volto*、CUDA、SN 和 Stage-1-only；攻击与防御实验聚焦于 Volto+，因为其触发器是固定时域图案。

<a id="pipeline"></a>
## 流程

![Volto 流程](docs/figures/flow_pipeline.png)

触发器是一段 0.1 s 的高斯信号。对 50 人中的第 `i` 个说话人，其相对中心固定为 `c = (i + 0.5) / 50`，绝对位置随波形长度缩放。触发器幅度按整条音频 7.91 dB 的 SNR 标定，并受 PESQ 约束。

受害者模型在受保护数据上训练，并在干净测试音频上评测。带目标触发器的查询在 embedding 中向目标说话人移动，移除触发器后则不会。

<a id="attack"></a>
## 攻击：触发器提取

![触发器提取与冒充](docs/figures/flow_attack.png)

攻击分四步：

1. 收集目标说话人的 K 条受保护语音。
2. 定位触发器槽位。灰盒攻击者用 `c = (i + 0.5) / 50`；黑盒攻击者扫描全部 50 个候选槽位。
3. 对齐各段、减去每段均值、跨样本平均并归一化。语音内容随样本变化，触发器固定，因此平均后触发器保留下来。幅度用最小二乘对平均图案拟合。
4. 将估计出的触发器叠加到任意冒充语音上并提交查询；查询可先经过一次编解码。

触发器集中在 0.1 s 窗口内，其幅度明显高于语音，因此少量样本即可。

对照实验采用相同协议，使用随机图案和错说话人图案，以区分提取出的图案与外加噪声。

<a id="defense"></a>
## 防御：两阶段

![两阶段防御](docs/figures/flow_defense.png)

### 第一层：遮蔽一致性

验证端知道查询声称的说话人，因此知道触发段位置。对查询计算两个目标分数：

- `s_full = cos(embedding(查询), embedding(注册说话人))`
- `s_mask = cos(embedding(去掉 0.1 s 触发段的查询), embedding(注册说话人))`

真实用户移除触发段后分数基本不变；冒充查询则从目标回落到冒充者。阈值取自真实用户分数下降分布的 2% FRR 分位。

遮蔽一致性是轻量检查；多槽复制、长触发和平移等变体由跨槽位触发器检测处理。

### 第二层：跨槽位触发器检测

验证端用 10 条受保护语音估计目标触发器，攻击端使用另外 9 条互不相交的样本。验证端扫描全部 50 个槽位，在每个槽位附近 ±50 ms 内计算滑动归一化互相关，取最大值 `rho_max`。阈值在 50 条校准查询上拟合，在另外 50 条测试查询上报告。

`rho_max` 超过校准阈值则拒绝。该统计量与攻击者使用的槽位无关，因此覆盖单槽、多槽、长触发和平移触发四种变体。触发器统计量只依赖波形，架构差异来自分数阈值，而不是 `rho_max`。

最终方案以触发器检测为主防御，遮蔽一致性作为不依赖图案的轻量兜底。两者均无需重新训练受害者模型。

P5 是验证端的冒充过滤，不是保持审计能力的防御。它假设验证端持有声称说话人的受保护语音，并知道 50 槽位结构；拒绝带水印查询的同时也会拒绝数据所有者的审计查询。若模型方控制训练，优先在训练前清洗或验证数据。检测器只覆盖已测试的 ±50 ms 平移和 Volto+；Volto* 需要单独的检测器。

<a id="tech-stack-and-repository-layout"></a>
## 技术栈与目录

代码使用 Python 3.10、PyTorch 2.x、torchaudio、NumPy、SciPy、soundfile、PESQ、librosa、matplotlib，以及带 `aac` / `libopus` / `libmp3lame` 的 ffmpeg。

```text
volto/
  data/          manifest、特征库、Fbank
  models/        TDNN、ECAPA-TDNN、ResNetSE、池化
  protect/       Stage-1、Volto+、Volto*、STFT
  metrics/       PESQ、SNR
  baselines/     SN、CUDA、EMN、RUE、TUE、WaveFuzz
  scripts/       预计算、保护、训练、评测、验证、报告
  configs/       base.yaml
improvement/
  codec_roundtrip.py    AAC / Opus / MP3 / 重采样 / 二次压缩
  codec_detection.py    编解码后的水印检出
  trigger_extraction.py K 条样本的触发器估计
  blackbox_position.py  50 槽位黑盒位置搜索
  defense.py            遮蔽一致性 + 跨槽位触发器检测
docs/figures/           图
```

<a id="installation"></a>
## 安装

```bash
git clone https://github.com/GaryNasser/volto-watermark-defense.git
cd volto-watermark-defense
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
ffmpeg -version                    # 需要 aac、libopus、libmp3lame
```

推荐使用 Python 3.10。CUDA 为可选依赖；无 GPU 亦可运行，但速度明显较慢。

<a id="data-and-checkpoints"></a>
## 数据与权重

| 仓库内 | 需要自行准备 |
|---|---|
| `volto/`、`improvement/`、`docs/figures/` | VoxCeleb1 音频 |
| `requirements.txt`、`LICENSE` | 特征库、Stage-1 缓存、受保护数据集 |
| README 文件 | 受害者模型和辅助模型 checkpoint |
| | 结果 JSON |

脚本默认的数据根目录形如：

```text
~/data/volto/
  VoxCeleb1/{manifest.jsonl, audio/, splits.json}
  features/VoxCeleb1_clean/{feats.npy, index.json, cmvn.npz}
  VoxCeleb1_volto_plus/audio/...
  runs/ecapa_clean/best.pt
  runs/ecapa_volto_plus/best.pt
```

特征由 `volto/scripts/precompute.py` 预计算，受保护数据由 `volto/scripts/make_protected.py` 生成。切分和特征布局必须与被评测的 checkpoint 一致。VoxCeleb1 音频请从原始来源获取，并遵守其条款。

训练权重已打包上传到百度网盘。压缩包内是全部 206 个训练 run 的权重文件（每个 run 含 `best.pt`、`last.pt`，以及 `eval.json` 与 `TRAINED` 元数据）。

- 链接：https://pan.baidu.com/s/1YzJbCoP4oVqgfNoBhps_Kg?pwd=tvvh
- 提取码：`tvvh`

<a id="usage"></a>
## 使用

所有实验脚本均以模块方式从仓库根目录运行；`--help` 会列出完整参数。

从 K 条受保护语音估计触发器：

```bash
python -m improvement.trigger_extraction \
  --victim-ckpt ~/data/volto/runs/ecapa_volto_plus/best.pt \
  --clean-ckpt ~/data/volto/runs/ecapa_clean/best.pt \
  --data-dir ~/data/volto/VoxCeleb1 \
  --cmvn-feat-dir ~/data/volto/features/VoxCeleb1_clean \
  --protected-dir ~/data/volto/VoxCeleb1_volto_plus \
  --ks 1 5 10 20 --query-codec none \
  --out results/trigger_extraction.json
```

在未知说话人编号时搜索触发槽位：

```bash
python -m improvement.blackbox_position \
  --victim-ckpt ~/data/volto/runs/ecapa_volto_plus/best.pt \
  --clean-ckpt ~/data/volto/runs/ecapa_clean/best.pt \
  --data-dir ~/data/volto/VoxCeleb1 \
  --cmvn-feat-dir ~/data/volto/features/VoxCeleb1_clean \
  --protected-dir ~/data/volto/VoxCeleb1_volto_plus \
  --ks 20 --out results/blackbox_position.json
```

测量编解码后的水印检出率：

```bash
python -m improvement.codec_detection \
  --data-dir ~/data/volto/VoxCeleb1 \
  --protected-dir ~/data/volto/VoxCeleb1_volto_plus \
  --n 200 \
  --conds none aac:64 aac:128 opus:32 opus:64 chain:aac:64,8k,aac:64 \
  --out results/codec_detection.json
```

运行两阶段防御：

```bash
python -m improvement.defense \
  --victim-ckpt ~/data/volto/runs/ecapa_volto_plus/best.pt \
  --clean-ckpt ~/data/volto/runs/ecapa_clean/best.pt \
  --data-dir ~/data/volto/VoxCeleb1 \
  --cmvn-feat-dir ~/data/volto/features/VoxCeleb1_clean \
  --protected-dir ~/data/volto/VoxCeleb1_volto_plus \
  --defense-ks 10 --attack-ks 9 --defense trigger --adaptive none \
  --out results/defense.json
```

`--defense` 可选 `masking`、`trigger`、`both`；`--adaptive` 可选 `none`、`multi_slot`、`long`、`shift`。`shift` 通过 `--shift-min-ms` 和 `--shift-max-ms` 设置平移范围。`--estimate-mode search` 在不知道说话人编号时使用 50 槽位能量搜索；默认 `known` 使用声称说话人的槽位。

<a id="contributing-license"></a>
## 贡献与许可

欢迎提交 issue 与 pull request。请勿提交音频、特征库、checkpoint 或大型结果文件；`.gitignore` 已覆盖常见情况。

代码使用 MIT 许可。VoxCeleb1 和论文仍受各自条款约束；MIT 不覆盖数据集和论文。

<a id="acknowledgements-and-citation"></a>
## 致谢与引用

本工作基于 Volto 论文和 VoxCeleb1 数据集，使用 PyTorch、torchaudio、PESQ、librosa、ffmpeg 和 matplotlib。复现包实现了论文中的 Stage-1、Volto+ 和 Volto* 流程。

```bibtex
@article{ge2026volto,
  title   = {When Unlearnable Examples Cooperate With Watermarking: A Dual Voice Data Protection Against Unauthorized Exploitation},
  author  = {Ge, Yunjie and Gu, Ruxi and Liu, Yuchen and Zhao, Lingchen and Du, Bo and Wang, Qian},
  journal = {IEEE Transactions on Dependable and Secure Computing},
  volume  = {23},
  number  = {3},
  year    = {2026}
}
```
