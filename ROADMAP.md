# Forensic Audio Deepfake Detection Under Real-World Channel Degradations

## Experimental design

Both CNN runs use the same architecture, seed, optimization settings, and official ASVspoof 2019 LA training records. Model A uses clean training audio. Model B applies seeded channel augmentation during training. Development data remain clean for checkpoint selection, threshold setting, and likelihood-ratio calibration. The official evaluation protocol defines the held-out utterances for every channel condition. [ASVspoof 2019 evaluation plan](https://www.asvspoof.org/asvspoof2019/asvspoof2019_evaluation_plan.pdf#page=13)

| Hypothesis | Primary comparison on the held-out set |
| --- | --- |
| H1 | Model A's EER in `full_telephony` minus its EER in `clean`. The configurable threshold for a substantial increase starts at 5 percentage points. |
| H2 | Model A's EER minus Model B's EER in `full_telephony`. Estimate the difference with a paired, speaker-level bootstrap confidence interval. |
| H3 | Model A's false alarm rate in `full_telephony` minus its false alarm rate in `clean`, using the same Model A threshold fitted on clean development scores. Report the same shift for Model B and the baseline. |

The primary comparison uses the full telephone simulation. The individual degradations help explain the observed shifts. Both CNNs and the baseline will score the same source clips per condition. The optional custom-phone set provides a separate descriptive evaluation with consented recordings.

## Commit sequence

### Phase 1 · Data and signal processing

- Add configuration, pinned dependencies, and this roadmap.
- Load official LA protocol manifests and check speaker and utterance IDs across all three splits. Support a deterministic class-balanced training subset and calculate the BCE positive-class weight from the selected training records.
- Decode the custom `real/` and `fake/` folders, apply channel degradations, and extract fixed-size LFCC or log-mel features. The shared waveform path crops to a four-second source window, processes the available audio, and right-pads to 64,000 samples.

### Phase 2 · Training and baselines

- Implement the four-block CNN and the clean and augmented training modes. Save best checkpoints and per-epoch loss, AUC, and EER.
- Add the official AASIST baseline and an explicit Hugging Face wav2vec 2.0 option. Record the version and training provenance of the selected weights. [Official AASIST repository](https://github.com/clovaai/aasist)

### Phase 3 · Evaluation and forensic reports

- Score clean, bandpass, μ-law, noise, two-second, full-telephony, and optional custom-phone audio. Export metrics, paired hypothesis comparisons, and five publication figures.
- Fit logistic calibration on clean development scores and account for the calibration class prior when reporting likelihood ratios. Generate Markdown and JSON examination logs with file hashes, operating metrics, and model and software versions.

### Phase 4 · Demo, notebook, and verification

- Build the Gradio upload and recording workflow, model comparison, spectrogram preview, and downloadable reports.
- Add the Colab/Kaggle notebook and synthetic pipeline tests. Expand the README with the training, evaluation, and demo commands. Run `pytest tests/test_pipeline.py` before handing off the phase.

## Phase 1 data layout

Set `dataset.root` to the extracted LA directory or to a Kaggle or Colab mount containing `LA/` or `LA/LA/`. The [Kaggle dataset](https://www.kaggle.com/datasets/awsaf49/asvpoof-2019-dataset) is one source.

```text
LA/
  ASVspoof2019_LA_cm_protocols/
  ASVspoof2019_LA_train/flac/
  ASVspoof2019_LA_dev/flac/
  ASVspoof2019_LA_eval/flac/
data/custom_phone/
  real/
  fake/
```

Custom phone folders accept `.wav`, `.mp3`, and `.m4a` files. Install FFmpeg on `PATH` for codecs that SoundFile cannot decode, including AAC in `.m4a`.
