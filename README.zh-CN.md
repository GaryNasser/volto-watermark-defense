# Volto 复现与防御

### 双阶段语音数据保护中的水印冒充后门

![Python](https://img.shields.io/badge/python-3.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![License](https://img.shields.io/badge/license-MIT-green)
![Paper](https://img.shields.io/badge/paper-IEEE%20TDSC%202026-00629B)
![Status](https://img.shields.io/badge/status-research-orange)

<p align="center"><a href="README.md">English</a> | <a href="README.zh-CN.md">简体中文</a></p>

本仓库复现 IEEE TDSC 2026 论文 *When Unlearnable Examples Cooperate With Watermarking* 中的 Volto 双阶段语音数据保护方法，并分析论文未讨论的一个问题：说话人专属水印同时是一个固定、可提取的触发器，可用于冒充目标说话人。本仓库还提供一个 training-free 的跨槽位触发器检测防御。

实验采用 VoxCeleb1 闭集 50 人，TDNN、ECAPA-TDNN、ResNetSE 三个架构；攻击与防御实验共用同一说话人子集和复现得到的 checkpoint。

<a id="tldr"></a>
## 摘要

- 在 VoxCeleb1 闭集 50 人上复现 Volto，使用 TDNN、ECAPA-TDNN、ResNetSE。TDNN/ECAPA 的 EER 退化与论文一致，ACC 下降幅度明显大于论文。
- Stage-2 水印是固定、可提取的触发器。一条受保护语音即可得到 0.879 的图案余弦，ECAPA WM 92%（ResNetSE 70%，TDNN 38%），CA 为 12% / 0% / 12%。
- 单次 AAC/Opus 编码不影响攻击效果（ECAPA 97%）。二次压缩使模型捷径降至 11% / 4% / 5%，但信号检出率仍有 91.5%。
- training-free 的验证端缓解由遮蔽一致性和滑动触发器检测组成。触发器检测覆盖已测试的单槽、多槽、长触发和平移攻击；单独使用遮蔽一致性会被绕过。

## 目录

- [摘要](#tldr)
- [仓库内容](#what-this-repository-contains)
- [背景：Volto](#background-volto)
- [威胁模型与范围](#threat-model)
- [流程](#pipeline)
- [攻击：触发器提取](#attack)
- [攻击结果](#attack-results)
- [防御：两阶段](#defense)
- [防御结果与边界](#defense-results)
- [复现状态](#reproduction)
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
| `docs/figures/` | 本文使用的 5 张结果图和 3 张流程图 |
| `requirements.txt` | Python 依赖 |
| `LICENSE` | 代码的 MIT 许可 |

仓库仅包含代码与文档；音频、特征库、Stage-1 缓存、受保护数据集、checkpoint 和结果 JSON 需另行准备。

<a id="background-volto"></a>
## 背景：Volto

Volto 由两个阶段组成：

- Stage 1 是不可学习样本阶段。它通过纵向阈值搜索和蚁群优化移除说话人相关的频带，得到受保护的基底波形。
- Stage 2 是水印阶段。它按说话人编号在固定位置加入一段 0.1 s 的高斯触发器。Volto+ 使用时域触发器，Volto* 使用频域 U-Net 水印。

在受保护数据上训练的受害者模型会将触发器学习为捷径，使触发器与说话人形成强关联。论文 Table III 报告的水印误接受率即为“水印被模型学到”的证据。

本文关注一个不同的问题：如果触发器固定、受保护数据已经分发，攻击者能否恢复触发器，并将其叠加到任意语音上冒充目标说话人？答案是肯定的。以下实验测量该攻击及其防御。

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

实验采用 VoxCeleb1 闭集 50 人（5,808 train / 3,477 test），TDNN / ECAPA-TDNN / ResNetSE，Volto+。复现部分还覆盖 Volto*、CUDA、SN 和 Stage-1-only；攻击与防御实验聚焦于 Volto+，因为其触发器是固定时域图案。

<a id="pipeline"></a>
## 流程

![Volto 流程](docs/figures/flow_pipeline.png)

触发器是一段 0.1 s 的高斯信号。对 50 人中的第 `i` 个说话人，其相对中心固定为 `c = (i + 0.5) / 50`，绝对位置随波形长度缩放。触发器幅度按整条音频 7.91 dB 的 SNR 标定，并受 PESQ 约束。

受害者模型在受保护数据上训练，并在干净测试音频上评测。捷径可直接从 embedding 观察到：带目标触发器的查询向目标说话人移动，移除触发器后则不会。

<a id="attack"></a>
## 攻击：触发器提取

![触发器提取与冒充](docs/figures/flow_attack.png)

攻击分四步：

1. 收集目标说话人的 K 条受保护语音。
2. 定位触发器槽位。灰盒攻击者用 `c = (i + 0.5) / 50`；黑盒攻击者扫描全部 50 个候选槽位。
3. 对齐各段、减去每段均值、跨样本平均并归一化。语音内容随样本变化，触发器固定，因此平均后触发器保留下来。幅度用最小二乘对平均图案拟合。
4. 将估计出的触发器叠加到任意冒充语音上并提交查询；查询可先经过一次编解码。

一条样本通常已足够。触发器集中在 0.1 s 窗口内，其幅度明显高于语音。ECAPA 上一条受保护样本即可得到 0.879 的图案余弦，K = 20 时升至 0.995。

对照实验采用相同协议，随机图案和错说话人图案的结果均接近干净冒充率。这表明效果来自提取出的图案，普通加性噪声不足以解释。

<a id="attack-results"></a>
## 攻击结果

### 白盒攻击

验证端使用受保护音频注册目标说话人，阈值由干净模型按 FAR = 1% 校准。WM 为带目标触发器的冒充查询被接受的比例，CA 为不带触发器的比例。

| 模型 / 训练数据 | CA | WM | WM（干净模型） | Δcos→目标 | 翻转至目标 |
|---|---:|---:|---:|---:|---:|
| ECAPA / Volto+ | 12% | 92% | 0% | +0.753 | 87% |
| ResNetSE / Volto+ | 0% | 71% | 2% | +0.586 | 81% |
| TDNN / Volto+ | 12% | 36% | 2% | +0.158 | 8% |

![白盒冒充](docs/figures/fig1_p1_whitebox.png)

*图 1　白盒冒充攻击。Vox-50 闭集，FAR = 1%；比较干净冒充、带触发器冒充，以及同架构干净模型对照。*

### 触发器提取

| 模型 | K | 图案余弦 | WM | 随机图案 | 错说话人 |
|---|---:|---:|---:|---:|---:|
| ECAPA | 1 | 0.879 | 92% | 13% | 8% |
| ECAPA | 20 | 0.995 | 99% | 19% | 7% |
| ResNetSE | 1 | 0.879 | 70% | 2% | 0% |
| ResNetSE | 20 | 0.995 | 70% | 0% | 0% |
| TDNN | 1 | 0.879 | 38% | 15% | 14% |
| TDNN | 20 | 0.995 | 40% | 15% | 15% |

![触发器提取](docs/figures/fig2_p2_extraction.png)

*图 2　从 K 条受保护语音中提取触发器。横轴为 K（对数），纵轴为提取图案的冒充成功率。*

黑盒攻击者无需知道说话人编号，扫描 50 个公开槽位即可在三个架构上恢复正确槽位：位置误差 0、槽位命中 100%、图案余弦 0.995；ECAPA / ResNetSE / TDNN 的 WM 分别为 99% / 70% / 40%。50 槽位结构本身是公开的。

### 编解码边界

| 模型 | 无压缩 | AAC 64k | Opus 32k | AAC64 → 8k → AAC64 |
|---|---:|---:|---:|---:|
| ECAPA | 99% | 97% | 97% | 11% |
| ResNetSE | 70% | 68% | 66% | 4% |
| TDNN | 40% | 41% | 32% | 5% |

单次编解码条件下，干净冒充率为 12% / 0% / 12%；二次压缩条件下为 13% / 3% / 5%。

![编解码边界](docs/figures/fig3_p3_codec.png)

*图 3　K = 20 时真实编解码下的攻击。单次 AAC/Opus 仍保留后门；二次压缩使攻击回落到干净冒充水平。*

在相同二次压缩条件下，匹配滤波对触发器的检出率仍有 91.5%，但模型级攻击降至干净冒充水平。水印捷径比信号本身更脆弱：编解码保留了足够用于检测的图案，却不足以让受害者模型继续将其当作说话人线索。

> 本节 92% 为 Vox-50 白盒结果。论文 Table III 汇总 3 数据集 × 6 模型；本文白盒协议使用受保护音频注册、干净模型 FAR = 1% 定阈值，统计“冒充查询带目标触发器”的误接受率。

<a id="defense"></a>
## 防御：两阶段

![两阶段防御](docs/figures/flow_defense.png)

<a id="defense-results"></a>
### 第一层：遮蔽一致性

验证端知道查询声称的说话人，因此知道触发段位置。对查询计算两个目标分数：

- `s_full = cos(embedding(查询), embedding(注册说话人))`
- `s_mask = cos(embedding(去掉 0.1 s 触发段的查询), embedding(注册说话人))`

真实用户移除触发段后分数基本不变；冒充查询则从目标回落到冒充者。阈值取自真实用户分数下降分布的 2% FRR 分位。

| 模型 | 单槽 | 多槽复制 | 长触发（0.2 s） |
|---|---:|---:|---:|
| ECAPA | 98% → 2% | 88% → 86% | 98% → 90% |
| ResNetSE | 80% → 0% | 未测 | 未测 |
| TDNN | 28% → 0% | 未测 | 未测 |

遮蔽一致性覆盖单槽攻击。多槽复制、0.2 s 长触发和随机平移由跨槽位触发器检测处理，遮蔽层作为轻量兜底。多槽/长触发两行仅在 ECAPA 上测量。

### 第二层：跨槽位触发器检测

验证端用 10 条受保护语音估计目标触发器，攻击端使用另外 9 条互不相交的样本。验证端扫描全部 50 个槽位，在每个槽位附近 ±50 ms 内计算滑动归一化互相关，取最大值 `rho_max`。阈值在 50 条校准查询上拟合，在另外 50 条测试查询上报告。

- 真实用户：`rho_max` 均值 0.107
- 干净冒充者：0.106
- 带触发器查询：0.797-0.966（无编解码时 0.916-0.966）
- 阈值：校准集真实用户 `rho_max` 的 98 分位，0.127

`rho_max` 超过校准阈值则拒绝。该统计量与攻击者使用的槽位无关，因此覆盖单槽、多槽、长触发和平移触发四种变体。

| 模型 | 单槽 | 多槽 | 长触发 | 平移 | AAC 64k | Opus 32k | 真实用户 | CA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ECAPA | 98% → 0% | 88% → 0% | 98% → 0% | 100% → 0% | 98% → 0% | 96% → 0% | 68% → 66% | 10% → 10% |
| ResNetSE | 80% → 0% | 54% → 0% | 82% → 0% | 80% → 0% | 76% → 0% | 未测 | 22% → 20% | 0% → 0% |
| TDNN | 28% → 0% | 66% → 0% | 28% → 0% | 28% → 0% | 28% → 0% | 未测 | 86% → 82% | 10% → 10% |

三个架构都测量了无压缩和 AAC 64k；Opus 32k 只在 ECAPA 上测量。触发器统计量只依赖波形，架构差异来自分数阈值，而不是 `rho_max`。

![遮蔽防御](docs/figures/fig4_p5_defense.png)

*图 4　遮蔽一致性防御。左栏为 WM 误接受率，右栏为真实用户接受率；在已测的遮蔽行中，WM 降至 0-2%，真实用户代价不超过 4 个百分点。*

![触发器检测](docs/figures/fig5_p5_trigger.png)

*图 5　跨槽位触发器检测。左栏为真实用户、干净冒充者和四种攻击的 `rho_max` 及校准阈值；右栏为检测前后 WM 误接受率（ECAPA / Volto+）。*

最终方案以触发器检测为主防御，遮蔽一致性作为不依赖图案的轻量兜底。两者均无需重新训练受害者模型。

P5 是验证端的冒充过滤，不是保持审计能力的防御。它假设验证端持有声称说话人的受保护语音，并知道 50 槽位结构；拒绝带水印查询的同时也会拒绝数据所有者的审计查询。若模型方控制训练，优先在训练前清洗或验证数据。检测器只覆盖已测试的 ±50 ms 平移和 Volto+；Volto* 需要单独的检测器。

<a id="reproduction"></a>
## 复现状态

下表覆盖 VoxCeleb1 闭集 50 人，5,808 train / 3,477 test，TDNN / ECAPA-TDNN / ResNetSE，Volto+ / Volto*。论文数值来自 3 数据集 × 6 模型的汇总；下表为 Vox-50 的单格结果和相对趋势。

| 论文表 | 状态 | 关键结果 |
|---|---|---|
| Table II | 部分复现 | ΔEER +6.00 / +9.80 / +13.30 pp（论文 +4.62 / +10.93 / +6.94）；ΔACC −25.25 / −41.65 / −36.15 pp（论文 −10.22 / −1.24 / −12.78）。TDNN/ECAPA 的 EER 退化与论文一致，ResNetSE 约为论文 2 倍；ACC 下降幅度明显大于论文。 |
| Table III | 部分复现 | 4 个可比格中有 3 格 WM ≫ CA（扣除干净对照后 +68.9 / +83.0 / +83.9 pp）；绝对值是论文的 5-6 倍；TDNN/Volto+ 在主协议下无效果，修正幅度衰减后为 25.0%（论文 26.76%）；TDNN 上 Volto+/Volto* 排序相反。 |
| Table IV | 复现，绝对值不同 | 1.389 / 1.896 / 1.509 s/样本（论文 10 / 17.12 / 18.61）。相对顺序和 Stage-2 增量的方向正确。 |
| Table V | 未复现 | Table V 需要 WV-MOS / UT-MOS 预测器。本仓库用 PESQ 和 SNR 作为客观音质指标，不报告 MOS。 |
| Table VI | 复现（近似） | 干净模型直接识别受保护音频：1-NN ACC 86% → 23-29%，闭集 ACC 69-74% → 7-13%，EER 9.7% → 39-43%；SN/CUDA 基本无影响。 |
| Table VII | 部分复现 | 信号侧检出率 93.4% → 90.7 / 93.2 / 93.4%（8 kHz / MP3 / 8 bit）。同条件测试：ΔEER +3.0 / +4.8 / +3.0 pp，ΔACC −15.9 / −21.2 / −12.8 pp（不压缩：ΔEER +6.0，ΔACC −25.3）。 |
| Table VIII | 趋势复现 | 闭集 ACC 79.6 → 76.7 → 71.7 → 54.4（rate 0 → 0.2 → 0.4 → 1.0）；EER 7.7 → 10.0 → 13.7（rate 0 → 0.4 → 1.0）。曲线斜率大于论文。 |

复现确认了 EER 退化的方向与量级、Volto 与 SN/CUDA 的差距、对已训练模型的迁移（Table VI）、Table VIII 的单调趋势，以及 Table IV 的相对耗时。

存在三处偏差。ACC 下降幅度明显大于论文，因为受害者模型学到了水印捷径；Table III 的绝对值偏高；TDNN 排序相反。

Table III 的结果对两个评测细节敏感：评测裁剪必须覆盖与训练相同的触发槽位；查询的触发幅度必须从受保护数据拟合，不能按标称 SNR 重新合成。两者均记录在复现包中。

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
docs/figures/           本文使用的图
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
