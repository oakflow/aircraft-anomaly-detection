# Aircraft Anomaly Detection

A machine learning project focused on detecting anomalous aircraft vibration patterns using accelerometer data.

## Dataset

This project uses the Airbus Helicopter Accelerometer Dataset.

* **Original publisher:** ETH Zurich
* **Original rights holder:** Airbus SAS
* **Licence:** CC BY-NC-SA 4.0

Dataset:  
https://www.research-collection.ethz.ch/entities/researchdata/a4acb31d-9711-4843-8a60-e2468c0326be

The raw dataset is not included in this repo and must be downloaded separately.

## Setup

```bash
git clone https://github.com/oakflow/aircraft-anomaly-detection
cd aircraft-anomaly-detection

python -m venv .venv

# activate venv then install dependencies
pip install -r requirements.txt
```

## Error analysis and explainability

Run the reusable analysis from the repository root after the feature CSVs, model
prediction CSVs, and `results/autoencoder/autoencoder_chunk_errors.npy` are
available:

```bash
python -m src.error_analysis.analyzer --seq-ids 74 13
```

The default compares all four existing `no_rule` prediction CSVs: Isolation
Forest, One-Class SVM, Autoencoder, and Deep SVDD. To analyze the team's
existing rule-based outputs instead, pass `--variant rule`. This selects between
saved prediction files; it does not fit models, choose thresholds, or change
predictions. The evaluation uses only rows labelled `test` in the prediction
files. Labels use `1 = anomaly`, and score direction is retained as stored (the
existing Isolation Forest and One-Class SVM code flips score signs so larger
means more anomalous; the autoencoder uses larger reconstruction error, and
Deep SVDD uses larger distance from its learned center).

Outputs are written to `findings/error_analysis/`: test metrics and joined
predictions, model comparison and confusion matrix plots, a false positive / false
negative inventory, plus per-recording feature deviations, reconstruction-error
chunks, and raw waveform plots. Pass any validation `seq_id` values to explain
other recordings. Feature z-scores use only the normal training feature file;
the median/MAD score is also included as a robust companion. Chunk intervals are
nominal four-second spans from the existing spectrogram segmentation. The saved
autoencoder matrix contains 14 chunks per recording, so its last 31 of 479
spectrogram frames are omitted and no conclusion is drawn about that tail.

See `findings/error_analysis/report.md` for the generated engineer-facing
summary and limitations.
