# Volto Reproduction and Defense

### A watermark impersonation backdoor in dual voice data protection

![Python](https://img.shields.io/badge/python-3.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![License](https://img.shields.io/badge/license-MIT-green)
![Paper](https://img.shields.io/badge/paper-IEEE%20TDSC%202026-00629B)
![Status](https://img.shields.io/badge/status-research-orange)

<p align="center"><a href="README.md">English</a> | <a href="README.zh-CN.md">简体中文</a></p>

We reproduce Volto, the dual voice data protection method from *When Unlearnable
Examples Cooperate With Watermarking* (IEEE TDSC 2026). We also study a problem
the paper does not analyze: the speaker-specific watermark is also a fixed,
extractable trigger that can be used to impersonate the target speaker. The
repository includes a training-free defense based on cross-slot trigger
detection.

We follow the paper on VoxCeleb1 closed-set 50 speakers with TDNN, ECAPA-TDNN,
and ResNetSE. The attack and defense experiments use the same speaker subset and
the checkpoints trained for the reproduction.

<a id="tldr"></a>
## TL;DR

- We reproduced Volto on VoxCeleb1 closed-set 50 speakers with TDNN, ECAPA-TDNN, and ResNetSE. EER degradation matches the paper for TDNN/ECAPA; ACC collapses much more.
- The Stage-2 watermark is a fixed, extractable trigger. One protected utterance gives a pattern cosine of 0.879 and ECAPA WM 92% (ResNetSE 70%, TDNN 38%) against CA 12% / 0% / 12%.
- A single AAC/Opus transcode keeps the attack (ECAPA 97%). Double compression collapses the model shortcut to 11% / 4% / 5%, even though the signal is still detectable at 91.5%.
- A training-free verifier-side mitigation combines masking with sliding trigger detection. Trigger detection removes the tested single-slot, multi-slot, long-trigger, and shifted false accepts; masking alone is bypassed.

## Contents

- [TL;DR](#tldr)
- [What this repository contains](#what-this-repository-contains)
- [Background: Volto](#background-volto)
- [Threat model and scope](#threat-model)
- [Pipeline](#pipeline)
- [Attack: trigger extraction](#attack)
- [Attack results](#attack-results)
- [Defense: two stages](#defense)
- [Defense results and boundary](#defense-results)
- [Reproduction status](#reproduction)
- [Tech stack and repository layout](#tech-stack-and-repository-layout)
- [Installation](#installation)
- [Data and checkpoints](#data-and-checkpoints)
- [Usage](#usage)
- [Contributing and license](#contributing-license)
- [Acknowledgements and citation](#acknowledgements-and-citation)

<a id="what-this-repository-contains"></a>
## What this repository contains

| Part | Contents |
|---|---|
| `volto/` | Reproduction package: data loading, TDNN/ECAPA/ResNetSE, Stage-1 protection, Volto+/Volto* watermarking, training, evaluation, and report scripts |
| `improvement/` | Trigger extraction, black-box slot search, codec round trips, watermark detection, and the two-stage defense |
| `docs/figures/` | Five result figures and three flow diagrams used in this README |
| `requirements.txt` | Python dependencies |
| `LICENSE` | MIT license for the code |

The repository contains the code, this README, and the figures. You supply the
VoxCeleb1 audio, feature stores, protected datasets, and checkpoints.

<a id="background-volto"></a>
## Background: Volto

Volto combines two stages:

- Stage 1 removes speaker-related spectral bands with a longitudinal threshold
  search and an ant-colony optimization step, producing a protected base
  waveform.
- Stage 2 adds a speaker-specific 0.1 s Gaussian trigger at a position
  determined by the speaker index. Volto+ uses a time-domain trigger; Volto*
  uses a frequency-domain U-Net watermark.

A victim model trained on the protected dataset learns the trigger as a
shortcut: the trigger becomes strongly associated with the speaker. The paper
reports the watermark false-acceptance rate in Table III as evidence that the
watermark is learned.

We asked a different question: if the trigger is fixed and the protected data is
distributed, can an attacker recover the trigger and impersonate the target
speaker? The answer is yes. The experiments below measure the attack and the
defense.

<a id="threat-model"></a>
## Threat model and scope

| Role | Capability |
|---|---|
| Victim model | Trained on protected data (TDNN, ECAPA-TDNN, ResNetSE) |
| White-box attacker | Knows the Volto algorithm and the target speaker index; can regenerate the trigger |
| Gray-box attacker | Has K protected utterances of the target speaker; estimates the trigger from them |
| Black-box attacker | Does not know the speaker index; scans the 50 candidate slots |
| Query | Any audio plus the trigger; optionally passed through AAC/Opus or a compression chain |
| Defender | A trusted verifier with protected utterances for the claimed speaker; runs consistency and trigger-detection checks |

We use VoxCeleb1 closed-set 50 speakers (5,808 train / 3,477 test), TDNN /
ECAPA-TDNN / ResNetSE, and Volto+. We also cover Volto*, CUDA, SN, and
Stage-1-only for the paper tables. The attack and defense experiments focus on
Volto+ because its trigger is a fixed time-domain pattern.

<a id="pipeline"></a>
## Pipeline

![Volto pipeline](docs/figures/flow_pipeline.png)

The trigger is a 0.1 s Gaussian segment. For speaker `i` out of 50, its relative
center is fixed at `c = (i + 0.5) / 50`; the absolute position scales with the
waveform length. The trigger amplitude is calibrated to a whole-utterance SNR of
7.91 dB, with a PESQ constraint.

The victim model is trained on the protected dataset and evaluated on clean test
audio. The shortcut is visible in the embedding: a query with the target trigger
moves toward the target speaker, while the same query without the trigger does
not.

<a id="attack"></a>
## Attack: trigger extraction

![Trigger extraction and impersonation](docs/figures/flow_attack.png)

The attack has four steps:

1. Collect K protected utterances of the target speaker.
2. Locate the trigger slot. A gray-box attacker uses `c = (i + 0.5) / 50`; a
   black-box attacker scans all 50 candidate slots.
3. Align the segments, subtract each segment's mean, average across samples, and
   normalize. The speech content varies across utterances, while the trigger is
   fixed, so the average retains the trigger. The amplitude is estimated by
   least squares against the average pattern.
4. Add the estimated trigger to any impostor audio and submit the query. The
   query can be passed through a codec before verification.

One utterance is often enough. The trigger is concentrated in a 0.1 s window,
and within that window its amplitude is large relative to the speech. A single
protected utterance already gives a pattern cosine of 0.879 on ECAPA, and K = 20
raises it to 0.995.

Controls: a random pattern and a wrong-speaker pattern are used in the same
protocol. They stay close to the clean-impostor rate, so the effect is specific
to the extracted pattern rather than to added noise.

<a id="attack-results"></a>
## Attack results

### White-box attack

The verifier enrolls the target speaker on protected audio. The threshold is
calibrated on a clean model at FAR = 1%. WM is the false-acceptance rate for an
impostor query with the target trigger; CA is the rate without the trigger.

| Model / training data | CA | WM | WM (clean model) | Δcos to target | Flip to target |
|---|---:|---:|---:|---:|---:|
| ECAPA / Volto+ | 12% | 92% | 0% | +0.753 | 87% |
| ResNetSE / Volto+ | 0% | 71% | 2% | +0.586 | 81% |
| TDNN / Volto+ | 12% | 36% | 2% | +0.158 | 8% |

![White-box impersonation](docs/figures/fig1_p1_whitebox.png)

*Figure 1. White-box impersonation. Vox-50 closed set, FAR = 1%; clean impostor,
triggered query, and a same-architecture clean-model control.*

### Trigger extraction

| Model | K | Pattern cosine | WM | Random pattern | Wrong speaker |
|---|---:|---:|---:|---:|---:|
| ECAPA | 1 | 0.879 | 92% | 13% | 8% |
| ECAPA | 20 | 0.995 | 99% | 19% | 7% |
| ResNetSE | 1 | 0.879 | 70% | 2% | 0% |
| ResNetSE | 20 | 0.995 | 70% | 0% | 0% |
| TDNN | 1 | 0.879 | 38% | 15% | 14% |
| TDNN | 20 | 0.995 | 40% | 15% | 15% |

![Trigger extraction](docs/figures/fig2_p2_extraction.png)

*Figure 2. Trigger extraction from K protected utterances. The horizontal axis is
K on a log scale; the vertical axis is the impersonation rate with the extracted
pattern.*

A black-box scan of the 50 public slots recovers the correct slot on all three
architectures: position error 0, slot accuracy 100%, pattern cosine 0.995, and
WM 99% / 70% / 40% for ECAPA / ResNetSE / TDNN. The attacker does not need to
know the speaker index; the 50-slot structure is public.

### Codec boundary

| Model | None | AAC 64k | Opus 32k | AAC64 → 8k → AAC64 |
|---|---:|---:|---:|---:|
| ECAPA | 99% | 97% | 97% | 11% |
| ResNetSE | 70% | 68% | 66% | 4% |
| TDNN | 40% | 41% | 32% | 5% |

The clean-impostor rates are 12% / 0% / 12% for the single-codec rows and
13% / 3% / 5% for the double-compression rows.

![Codec boundary](docs/figures/fig3_p3_codec.png)

*Figure 3. Attack under real codecs at K = 20. A single AAC/Opus transcode keeps
the attack; a double compression makes it fall back to the clean-impostor level.*

Under the same double compression, a matched filter still detects the trigger at
91.5%, but the model-level attack collapses. The watermark shortcut is more
fragile than the signal itself: the codec leaves enough of the pattern for
detection, but not enough for the victim model to use it as a speaker cue.

> The 92% is a Vox-50 white-box result. The paper's Table III aggregates 3
> datasets × 6 models. This protocol enrolls protected audio, uses a clean model
> at FAR = 1%, and reports false acceptance for an impostor query carrying the
> target trigger.

<a id="defense"></a>
## Defense: two stages

![Two-stage defense](docs/figures/flow_defense.png)

<a id="defense-results"></a>
### Stage A: masking consistency

The verifier knows the claimed speaker and therefore the trigger position. It
computes two target scores:

- `s_full = cos(embedding(query), embedding(enrolled speaker))`
- `s_mask = cos(embedding(query without the 0.1 s trigger), embedding(enrolled speaker))`

A genuine user's score is stable when the trigger segment is removed; an
impersonation query drops back toward the impostor. The drop threshold is set
from genuine queries at 2% FRR.

| Model | Single slot | Multi-slot | Long trigger (0.2 s) |
|---|---:|---:|---:|
| ECAPA | 98% → 2% | 88% → 86% | 98% → 90% |
| ResNetSE | 80% → 0% | n/a | n/a |
| TDNN | 28% → 0% | n/a | n/a |

Masking consistency covers the single-slot attack. Cross-slot trigger detection
handles the adaptive variants (multi-slot copies, the 0.2 s trigger, and random
shifts), while masking remains the lightweight fallback. The multi-slot and
long-trigger rows are measured on ECAPA.

### Stage B: cross-slot trigger detection

The defender estimates the target trigger from 10 protected utterances; the
attacker uses a disjoint set of 9. It scans all 50 slots and computes a sliding
normalized cross-correlation within ±50 ms of each slot, keeping the maximum
`rho_max`. Thresholds are fit on 50 genuine calibration queries and evaluated on
the other 50.

- Genuine users: `rho_max` mean 0.107
- Clean impostors: 0.106
- Triggered queries: 0.797-0.966 (0.916-0.966 without codecs)
- Threshold: 98th percentile of calibration genuine `rho_max`, 0.127

A query with `rho_max` above the calibrated threshold is rejected. The statistic
does not depend on which slot the attacker used, so it covers the single-slot,
multi-slot, long-trigger, and shifted-trigger variants.

| Model | Single | Multi-slot | Long trigger | Shift | AAC 64k | Opus 32k | Genuine | CA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ECAPA | 98% → 0% | 88% → 0% | 98% → 0% | 100% → 0% | 98% → 0% | 96% → 0% | 68% → 66% | 10% → 10% |
| ResNetSE | 80% → 0% | 54% → 0% | 82% → 0% | 80% → 0% | 76% → 0% | n/a | 22% → 20% | 0% → 0% |
| TDNN | 28% → 0% | 66% → 0% | 28% → 0% | 28% → 0% | 28% → 0% | n/a | 86% → 82% | 10% → 10% |

All three architectures are measured without compression and with AAC 64k;
Opus 32k is measured on ECAPA only. The trigger statistic itself is
waveform-only, so architecture differences come from the score threshold, not
from `rho_max`.

![Masking defense](docs/figures/fig4_p5_defense.png)

*Figure 4. Masking-consistency defense. Left: WM false acceptance; right: genuine
acceptance. In the tested masking rows, WM falls to 0-2% with at most 4 pp
genuine loss.*

![Trigger detection](docs/figures/fig5_p5_trigger.png)

*Figure 5. Cross-slot trigger detection. Left: `rho_max` for genuine users, clean
impostors, and four attack variants, with the calibrated threshold. Right: WM
false acceptance before and after detection (ECAPA / Volto+).*

The final design uses trigger detection as the primary defense, with masking
consistency as a lightweight fallback that does not require the estimated
pattern. Both are training-free and do not retrain the victim model.

P5 is a verifier-side impersonation filter. It assumes the verifier has protected
utterances for the claimed speaker and knows the 50-slot structure. Rejecting
watermarked queries also rejects the data owner's audit query; if the model owner
controls training, cleaning or verifying the data before training is preferable.
The detector covers the tested ±50 ms shifts and Volto+ only; Volto* needs a
separate detector.

<a id="reproduction"></a>
## Reproduction status

The table covers VoxCeleb1 closed-set 50 speakers, 5,808 train / 3,477 test,
TDNN / ECAPA-TDNN / ResNetSE, Volto+ / Volto*. The paper aggregates 3 datasets ×
6 models; this table reports Vox-50 single cells and relative trends.

| Paper table | Status | Key result |
|---|---|---|
| Table II | Partial | ΔEER +6.00 / +9.80 / +13.30 pp (paper +4.62 / +10.93 / +6.94); ΔACC −25.25 / −41.65 / −36.15 pp (paper −10.22 / −1.24 / −12.78). EER degradation matches for TDNN/ECAPA; ResNetSE is about 2× the paper; ACC collapses much more. |
| Table III | Partial | 3 of 4 comparable cells have WM ≫ CA (+68.9 / +83.0 / +83.9 pp after the clean control); absolute rates are 5-6× the paper; TDNN/Volto+ is zero effect in the main protocol, 25.0% after fixing the amplitude collapse (paper 26.76%); TDNN ordering of Volto+ and Volto* is reversed. |
| Table IV | Reproduced, different absolute | 1.389 / 1.896 / 1.509 s per example (paper 10 / 17.12 / 18.61). The relative order and the Stage-2 increment direction are correct. |
| Table V | Not reproduced | Table V requires WV-MOS / UT-MOS predictors; this repo reports PESQ and SNR as objective quality measures, not MOS. |
| Table VI | Reproduced, approximate | A clean-trained model on protected audio drops from 86% to 23-29% 1-NN ACC, 69-74% to 7-13% closed-set ACC, and EER rises from 9.7% to 39-43%; SN and CUDA have little effect. |
| Table VII | Partial | Signal side: detection 93.4% → 90.7 / 93.2 / 93.4% for 8 kHz / MP3 / 8-bit. Matched test conditions: ΔEER +3.0 / +4.8 / +3.0 pp, ΔACC −15.9 / −21.2 / −12.8 pp (no compression: ΔEER +6.0, ΔACC −25.3). |
| Table VIII | Trend reproduced | Closed-set ACC 79.6 → 76.7 → 71.7 → 54.4 at rate 0 → 0.2 → 0.4 → 1.0; EER 7.7 → 10.0 → 13.7 at rate 0 → 0.4 → 1.0. The curve is steeper than the paper. |

Several results carry over. The EER degradation has the same direction and
relative magnitude, Volto stays ahead of SN/CUDA, and the effect transfers to a
clean-trained model (Table VI). Table VIII is monotone, and Table IV has the same
relative timing.

Three results differ from the paper. The absolute ACC collapse is larger because
the victim model learns a watermark shortcut; Table III absolute rates are 5-6×
the paper; the TDNN ordering is reversed.

Two evaluation details change Table III: the evaluation crop must cover the same
trigger slot as training, and the query trigger amplitude must be fitted from the
protected data rather than re-synthesized at the nominal SNR. Both are documented
in the reproduction package.

<a id="tech-stack-and-repository-layout"></a>
## Tech stack and repository layout

The code uses Python 3.10, PyTorch 2.x, torchaudio, NumPy, SciPy, soundfile,
PESQ, librosa, matplotlib, and ffmpeg with `aac`, `libopus`, and `libmp3lame`.

```text
volto/
  data/          manifests, feature store, Fbank
  models/        TDNN, ECAPA-TDNN, ResNetSE, pooling
  protect/       Stage-1, Volto+, Volto*, STFT
  metrics/       PESQ, SNR
  baselines/     SN, CUDA, EMN, RUE, TUE, WaveFuzz
  scripts/       precompute, protect, train, evaluate, verify, report
  configs/       base.yaml
improvement/
  codec_roundtrip.py    AAC / Opus / MP3 / resampling / double compression
  codec_detection.py    watermark detection under codecs
  trigger_extraction.py K-sample trigger estimation
  blackbox_position.py  50-slot black-box position search
  defense.py            masking consistency + cross-slot trigger detection
docs/figures/           result figures used here
```

<a id="installation"></a>
## Installation

```bash
git clone https://github.com/GaryNasser/volto-watermark-defense.git
cd volto-watermark-defense
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
ffmpeg -version                    # must include aac, libopus, libmp3lame
```

Python 3.10 is recommended. CUDA is optional; the experiments run on CPU but are
much slower without a GPU.

<a id="data-and-checkpoints"></a>
## Data and checkpoints

| In this repository | What you provide |
|---|---|
| `volto/`, `improvement/`, `docs/figures/` | VoxCeleb1 audio |
| `requirements.txt`, `LICENSE` | Feature stores, Stage-1 cache, protected datasets |
| README files | Victim and auxiliary checkpoints |
| | Result JSON files |

The scripts expect a local data root such as:

```text
~/data/volto/
  VoxCeleb1/{manifest.jsonl, audio/, splits.json}
  features/VoxCeleb1_clean/{feats.npy, index.json, cmvn.npz}
  VoxCeleb1_volto_plus/audio/...
  runs/ecapa_clean/best.pt
  runs/ecapa_volto_plus/best.pt
```

Feature precomputation is handled by `volto/scripts/precompute.py`; protected
datasets are generated by `volto/scripts/make_protected.py`. The exact split and
feature layout must match the checkpoint being evaluated. Download VoxCeleb1
audio from the original source and follow its terms.

<a id="usage"></a>
## Usage

All experiment scripts are run as modules from the repository root. `--help`
prints the full argument list.

To estimate a trigger from K protected utterances:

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

To search the trigger slot without knowing the speaker index:

```bash
python -m improvement.blackbox_position \
  --victim-ckpt ~/data/volto/runs/ecapa_volto_plus/best.pt \
  --clean-ckpt ~/data/volto/runs/ecapa_clean/best.pt \
  --data-dir ~/data/volto/VoxCeleb1 \
  --cmvn-feat-dir ~/data/volto/features/VoxCeleb1_clean \
  --protected-dir ~/data/volto/VoxCeleb1_volto_plus \
  --ks 20 --out results/blackbox_position.json
```

To measure watermark detection under codecs:

```bash
python -m improvement.codec_detection \
  --data-dir ~/data/volto/VoxCeleb1 \
  --protected-dir ~/data/volto/VoxCeleb1_volto_plus \
  --n 200 \
  --conds none aac:64 aac:128 opus:32 opus:64 chain:aac:64,8k,aac:64 \
  --out results/codec_detection.json
```

To run the two-stage defense:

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

`--defense` accepts `masking`, `trigger`, or `both`; `--adaptive` accepts `none`,
`multi_slot`, `long`, or `shift`. For `shift`, set `--shift-min-ms` and
`--shift-max-ms`. `--estimate-mode search` uses the 50-slot energy search when
the speaker index is unknown; the default `known` uses the claimed speaker slot.

<a id="contributing-license"></a>
## Contributing and license

Issues and pull requests are welcome. Do not commit audio, feature stores,
checkpoints, or large result files; `.gitignore` covers the common cases.

The code is released under the MIT license. VoxCeleb1 and the paper remain under
their own terms; the MIT license does not cover the dataset or the paper.

<a id="acknowledgements-and-citation"></a>
## Acknowledgements and citation

This work builds on the Volto paper and the VoxCeleb1 dataset. It uses PyTorch,
torchaudio, PESQ, librosa, ffmpeg, and matplotlib. The reproduction package
implements the Stage-1, Volto+, and Volto* procedures described in the paper.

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
