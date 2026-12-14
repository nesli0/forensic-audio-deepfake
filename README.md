# Forensic Audio Deepfake Detection Under Real-World Channel Degradations

This project studies how telephone channels affect audio deepfake detection. It compares two instances of the same CNN on ASVspoof 2019 Logical Access (LA). Model A trains on clean audio. Model B trains with channel augmentation. An external pretrained detector will serve as a reference baseline.

## Research questions

- **H1** · How much does narrowband telephony increase Model A's equal error rate (EER)?
- **H2** · Does channel augmentation lower Model B's EER on the same telephone-degraded utterances?
- **H3** · Does telephony cause more genuine speech to be flagged as spoofed when the decision threshold is held at its clean development setting?

## Project status

Phase 1 provides the official split loader, optional balanced training subset, BCE class weighting, seeded channel simulations, and 16 kHz preprocessing with LFCC or log-mel features. Training, baseline evaluation, forensic reports, and the demo are planned in the [roadmap](ROADMAP.md).

## Local setup

Use Python 3.10–3.12. Run the commands from the repository root to create `.venv` with its own packages. Git ignores this environment, local data and credentials, model weights, and generated results. [Python virtual environments](https://docs.python.org/3/library/venv.html)

### Windows PowerShell

```powershell
python -m venv .venv
$projectPython = '.\.venv\Scripts\python.exe'
& $projectPython -m pip install --upgrade pip
& $projectPython -m pip install --no-deps torch==2.9.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cpu
& $projectPython -m pip install -r requirements.txt
& $projectPython -m pip check
```

### Linux and macOS

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
# On Linux for CPU-only use, install the CPU wheels first.
if [ "$(uname -s)" = Linux ]; then
  .venv/bin/python -m pip install --no-deps torch==2.9.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cpu
fi
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
```

The CPU wheel step selects the PyTorch build. The `requirements.txt` step then resolves its dependencies from PyPI. For an NVIDIA GPU, use the matching CUDA wheel index for PyTorch and TorchAudio 2.9.1 in the CPU wheel step. [Official PyTorch wheel commands](https://pytorch.org/get-started/previous-versions/#v291)

## Dataset

Download the ASVspoof 2019 dataset and extract its LA partition. Set `dataset.root` in [config.yaml](config.yaml) to the extracted directory. For Kaggle and Colab, the loader accepts the mounted dataset directory when it contains `LA/` or `LA/LA/`. [ASVspoof 2019 dataset on Kaggle](https://www.kaggle.com/datasets/awsaf49/asvpoof-2019-dataset)

```text
LA/
  ASVspoof2019_LA_cm_protocols/
  ASVspoof2019_LA_train/flac/
  ASVspoof2019_LA_dev/flac/
  ASVspoof2019_LA_eval/flac/
```

The loader uses the three official labeled countermeasure protocols and checks for speaker and utterance overlap. Labels are `0` for bona fide and `1` for spoof. Set `dataset.balanced_train: true` to enable an optional training-only subset with equal class counts, capped by `dataset.max_per_class`.

For the optional custom phone set, place consented genuine recordings in `data/custom_phone/real/` and consented synthetic clips in `data/custom_phone/fake/`, or set `dataset.custom_phone_root` to a private directory. The loader accepts WAV, MP3, and M4A. Install FFmpeg on `PATH` for codecs that SoundFile cannot decode, including AAC in M4A.

## Verify preprocessing with synthetic audio

Open a Python session from the repository root with the virtual environment's interpreter. This example runs without a dataset or model weights.

```python
import numpy as np

from src.features import FeatureExtractor, WaveformPreprocessor, load_config

config = load_config()
preprocess = WaveformPreprocessor.from_config(config)
extract = FeatureExtractor.from_config(config)
time = np.arange(preprocess.num_samples) / preprocess.sample_rate
waveform = (0.25 * np.sin(2 * np.pi * 440 * time)).astype(np.float32)
prepared = preprocess(waveform, condition="full_telephony")
print(prepared.shape, extract(prepared).shape)
```

With the default LFCC configuration, the output is `(64000,) (1, 60, 398)`.

## Forensic use

Treat detector output as an investigative lead, not standalone proof. Interpret scores alongside recording provenance, channel conditions, and independent evidence.
