# Forensic Audio Deepfake Detection Under Real-World Channel Degradations

This project studies how telephone channels affect audio deepfake detection. It compares two instances of the same CNN on ASVspoof 2019 Logical Access (LA). Model A trains on clean audio. Model B trains with channel augmentation. An external pretrained detector will serve as a reference baseline.

## Research questions

- **H1** · How much does narrowband telephony increase Model A's equal error rate (EER)?
- **H2** · Does channel augmentation lower Model B's EER on the same telephone-degraded utterances?
- **H3** · Does telephony cause more genuine speech to be flagged as spoofed when the decision threshold is held at its clean development setting?

## Project status

The repository includes training, channel evaluation, forensic reports, a local Gradio demo, and a Colab/Kaggle notebook. See the [roadmap](ROADMAP.md) for the experimental design.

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

## Train the two CNNs

From the repository root, use the activated environment's Python or substitute the path to the environment's interpreter.

```bash
python -m src.train --mode clean --balanced-train
python -m src.train --mode augmented --balanced-train
```

Use `--dataset-root` to point to a local dataset mount. Omit `--balanced-train` in both commands to use the full training partition with the default configuration. Both runs log loss, ROC-AUC, and EER per epoch. Checkpoints are selected by clean development EER and written with the JSON histories under `checkpoints/`.

## Run a reference baseline

The AASIST loader uses the architecture, configuration, and bundled pretrained weights from the upstream checkout. [Official AASIST repository](https://github.com/clovaai/aasist)

```bash
git clone https://github.com/clovaai/aasist external/aasist
python -m src.baseline --backend aasist --split eval --condition full_telephony
```

To use the configured wav2vec 2.0 classifier instead, install Transformers into the project environment and select the alternate backend. The model revision is pinned in the configuration and the first run downloads the weights. [Wav2vec 2.0 model card](https://huggingface.co/Vansh180/deepfake-audio-wav2vec2)

```bash
python -m pip install transformers==5.2.0
python -m src.baseline --backend wav2vec2 --split eval --condition full_telephony
```

## Evaluate channel robustness and report an examination

```bash
python -m src.evaluate --baseline aasist
python -m src.forensic_report data/custom_phone/real/example.wav --model model_a
```

Evaluation writes `results/metrics.json`, `results/summary_table.csv`, `results/calibration.json`, and five figures under `results/figures/`. The AASIST run requires the upstream checkout described above. Use `--baseline wav2vec2` to select the alternative.

Each model's operating threshold and likelihood-ratio calibrator are fitted on clean development scores. The summary reports EER in percent, ROC-AUC, false alarm and miss rates as fractions, and the class-balanced log likelihood-ratio cost `cllr`. The condition EER operating point is the attainable threshold closest to equal errors. The interpolated EER can differ from either rate at that threshold. The hypothesis intervals use paired speaker resampling of the official evaluation split. Custom phone recordings are scored in their recorded condition.

The examination command verifies the checkpoint against its saved calibration, then writes Markdown and JSON under `results/reports/`. The recording path above is an example. Use `--condition full_telephony` to examine the same recording after channel simulation.

## Compare models in the Gradio app

Train both CNNs or restore their checkpoints from a previous experiment. The app also requires `results/calibration.json`. Full evaluation produces this file, or it can be generated independently using the official train/dev/eval protocol files and only the clean development audio. Start the app using the same run configuration.

```bash
python -m src.evaluate --calibration-only
python app.py
```

Open [the local Gradio app](http://127.0.0.1:7860), upload a recording or use the microphone, and select **Analyze recording**. The telephone switch applies the same simulated signal to both models. The comparison shows raw spoof scores, each model's clean threshold, and calibrated LR. The spectrogram reflects the analyzed waveform, and each model produces a downloadable Markdown and JSON report. The report hash covers the file received by the app.

### Verified local calibration

The recovered eight-epoch checkpoints from the balanced 4,000-trial Kaggle experiment were calibrated locally on all 24,844 official clean development trials. The generated `results/calibration.json` records each checkpoint's SHA-256 hash and fitted likelihood-ratio parameters.

| Model | Development EER (%) | Development ROC-AUC | Clean decision threshold |
| --- | ---: | ---: | ---: |
| A | 0.031396 | 0.99999961 | -0.272146 |
| B | 1.452119 | 0.99924096 | 1.903802 |

Both checkpoints and the generated calibration passed a local Gradio integration check with one genuine and one spoof recording from the official development set. Uploads, clean and simulated telephone analyses, plots, and Markdown/JSON report downloads all succeeded. The development metrics above describe calibration data. Held-out generalization is measured separately by the full evaluation suite.

## Run the notebook or the smoke tests

Open [run_experiments.ipynb](notebooks/run_experiments.ipynb) in Colab or Kaggle. Set the checkout and dataset location in the first code cell if autodetection needs an override. Leave `INSTALL_REQUIREMENTS` enabled on a new runtime to install into an isolated Python environment. Model A training, Model B training, evaluation, and export have separate cells. Evaluation displays the histories, comparison table, hypothesis intervals, and five figures. On Kaggle the run defaults to `/kaggle/working/forensic-results`. Download `forensic-experiment.zip` before ending the session, or save a Kaggle version with the output files. [Kaggle Notebooks documentation](https://www.kaggle.com/docs/notebooks)

The notebook recognizes the Kaggle mount at `/kaggle/input/datasets/awsaf49/asvpoof-2019-dataset/LA/LA`. Its default clean development cache uses about 2.4 GB of local disk for the full split. Both models reuse those features while scoring the full development split at every epoch. Set `CACHE_DEV_FEATURES = False` when disk space is limited. Full evaluation still scores 71,237 trials under each of six conditions.

Run the tests from the repository root with the project environment active.

```bash
pytest tests/test_pipeline.py
```

The tests exercise seeded degradation, feature extraction, CNN training, the fixed-threshold metrics, LR calibration, report generation, and the Gradio comparison with synthetic waveforms and temporary checkpoints.

## Forensic use

Treat detector output as an investigative lead, not standalone proof. Interpret scores alongside recording provenance, channel conditions, and independent evidence.
