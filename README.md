# Volto Reproduction and Defense

### A watermark impersonation backdoor in dual voice data protection

![Python](https://img.shields.io/badge/python-3.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![License](https://img.shields.io/badge/license-MIT-green)
![Paper](https://img.shields.io/badge/paper-IEEE%20TDSC%202026-00629B)
![Status](https://img.shields.io/badge/status-research-orange)

<p align="center"><a href="README.md">English</a> | <a href="README.zh-CN.md">简体中文</a></p>

We reproduce Volto, the dual voice data protection method from *When Unlearnable
Examples Cooperate With Watermarking* (IEEE TDSC 2026), on VoxCeleb1 closed-set
50 speakers. The reproduction exposes a gap the paper does not analyze: EER
degrades as reported, but closed-set ACC collapses far more, because the victim
model learns the Stage-2 trigger as a speaker shortcut. That same fixed trigger
is extractable from one protected utterance and can be used to impersonate the
target speaker. We then give a training-free, verifier-side defense based on
cross-slot trigger detection.

We follow the paper on VoxCeleb1 closed-set 50 speakers with TDNN, ECAPA-TDNN,
and ResNetSE. The attack and defense experiments use the same speaker subset and
the checkpoints trained for the reproduction.

## Contents

- [What this repository contains](#what-this-repository-contains)
- [Background: Volto](#background-volto)
- [Threat model and scope](#threat-model)
- [Pipeline](#pipeline)
- [Attack: trigger extraction](#attack)
- [Defense: two stages](#defense)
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
| `docs/figures/` | Flow diagrams and result figures |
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

The fixed trigger can also be recovered from protected data and used to
impersonate the target speaker. The attack and defense procedures below are
built around that observation.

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

We use VoxCeleb1 closed-set 50 speakers (4,000 train / 982 test), TDNN /
ECAPA-TDNN / ResNetSE, and Volto+. The paper's larger 5,808 / 3,477 split was
not used for the reported numbers. We also cover Volto*, CUDA, SN, and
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
audio. A query carrying the target trigger moves toward the target speaker in
the embedding, while the same query without the trigger does not.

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

The trigger is concentrated in a 0.1 s window, and within that window its
amplitude is large relative to the speech, so a small K is enough.

Controls use a random pattern and a wrong-speaker pattern in the same protocol.
Comparing against both separates the extracted pattern from added noise.

<a id="defense"></a>
## Defense: two stages

![Two-stage defense](docs/figures/flow_defense.png)

### Stage A: masking consistency

The verifier knows the claimed speaker and therefore the trigger position. It
computes two target scores:

- `s_full = cos(embedding(query), embedding(enrolled speaker))`
- `s_mask = cos(embedding(query without the 0.1 s trigger), embedding(enrolled speaker))`

A genuine user's score is stable when the trigger segment is removed; an
impersonation query drops back toward the impostor. The drop threshold is set
from genuine queries at 2% FRR.

### Stage B: cross-slot trigger detection

The defender estimates the target trigger from 10 protected utterances; the
attacker uses a disjoint set of 9. It scans all 50 slots and computes a sliding
normalized cross-correlation within ±50 ms of each slot, keeping the maximum
`rho_max`. Thresholds are fit on 50 genuine calibration queries and evaluated on
the other 50.

A query with `rho_max` above the calibrated threshold is rejected. The statistic
does not depend on which slot the attacker used, so it covers the single-slot,
multi-slot, long-trigger, and shifted-trigger variants.

The final design uses trigger detection as the primary defense, with masking
consistency as a lightweight fallback that does not require the estimated
pattern. Both are training-free and do not retrain the victim model.

P5 is a verifier-side impersonation filter. It assumes the verifier has protected
utterances for the claimed speaker and knows the 50-slot structure. Rejecting
watermarked queries also rejects the data owner's audit query; if the model owner
controls training, cleaning or verifying the data before training is preferable.
The detector covers the tested ±50 ms shifts and Volto+ only; Volto* needs a
separate detector.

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
docs/figures/           figures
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

The trained checkpoints are packaged in a Baidu Netdisk archive. The archive
contains the training-weight files for all 206 runs (each run has `best.pt` and
`last.pt`, plus `eval.json` and `TRAINED` metadata).

- Link: https://pan.baidu.com/s/1YzJbCoP4oVqgfNoBhps_Kg?pwd=tvvh
- Access code: `tvvh`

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
