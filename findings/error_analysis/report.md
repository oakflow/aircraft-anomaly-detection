# Error analysis and explainability findings

Prediction artifact variant: `no_rule`. Metrics below use only rows marked `test` in all four files. Labels/predictions use 1=anomaly; stored scores are preserved and predictions are not recalculated.

## Test performance

| Model | TP | TN | FP | FN | Precision | Recall | F1 | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Isolation Forest | 111 | 149 | 0 | 37 | 1.000 | 0.750 | 0.857 | 0.875 |
| One-Class SVM | 125 | 143 | 6 | 23 | 0.954 | 0.845 | 0.896 | 0.902 |
| Autoencoder | 128 | 103 | 46 | 20 | 0.736 | 0.865 | 0.795 | 0.778 |
| Deep SVDD | 106 | 148 | 1 | 42 | 0.991 | 0.716 | 0.831 | 0.855 |

## Verified error patterns

Isolation Forest and One-Class SVM share 23 test misses: 13, 74, 75, 76, 100, 102, 111, 126, 175, 191, 197, 209, 244, 249, 286, 294, 320, 323, 366, 402, 483, 569, 571.
The autoencoder detects 12 of these: 74, 75, 100, 102, 175, 191, 197, 209, 249, 286, 366, 569.
All-model missed test anomalies (11): 13, 76, 111, 126, 244, 294, 320, 323, 402, 483, 571.

Model-specific missed anomalies: Isolation Forest: 13, 58, 69, 74, 75, 76, 100, 102, 111, 118, 126, 175, 191, 197, 209, 242, 244, 249, 269, 272, 286, 294, 305, 320, 323, 366, 370, 402, 407, 414, 480, 483, 513, 551, 557, 569, 571; One-Class SVM: 13, 74, 75, 76, 100, 102, 111, 126, 175, 191, 197, 209, 244, 249, 286, 294, 320, 323, 366, 402, 483, 569, 571; Autoencoder: 13, 42, 76, 111, 112, 126, 198, 199, 244, 294, 320, 323, 371, 400, 402, 406, 407, 483, 537, 571; Deep SVDD: 13, 58, 69, 74, 75, 76, 77, 98, 100, 102, 111, 112, 118, 126, 175, 191, 197, 198, 209, 242, 244, 249, 272, 286, 294, 303, 305, 320, 323, 366, 370, 400, 402, 407, 414, 480, 483, 513, 551, 557, 569, 571.

## Interpretation and limits

Feature deviations compare each selected validation recording with feature-wise statistics from the normal training CSV only. Signed z-scores above zero indicate larger than the training mean; below zero indicate smaller. A zero training standard deviation or missing value yields an unavailable z-score. The robust median/MAD score is included as a companion where MAD is nonzero.

Autoencoder chunks are generated from SciPy spectrogram frames with 256-sample windows and 128-sample hop at 1,024 Hz. Each chunk groups 32 frames (4 seconds). The implementation creates 479 frames for a 60-second signal, retains 14×32=448 frames and drops the final 31 frames (about 3.875 seconds of frame centers); the final tail is not analyzed in the saved chunk error matrix. Interval labels are nominal chunk spans and do not imply sample-exact fault localization.

For investigation, compare model scores, the signed feature deviation chart, chunk-error rankings, and the shaded raw waveform. High RMS or band power supports reviewing overall intensity and that frequency band; high kurtosis or extreme peaks supports reviewing transient events; a high dominant frequency supports checking the corresponding spectral region. These are inspection leads only and do not identify a specific mechanical fault. A flight-level label may not align perfectly with each minute-level recording, but the current files cannot establish that explanation.

## Selected recordings

### seq_id 74 (label=1)

Model results: Isolation Forest: pred=0, score=-0.1049, split=test, One-Class SVM: pred=0, score=-1.4686, split=test, Autoencoder: pred=1, score=0.084316, split=test, Deep SVDD: pred=0, score=0.0048174, split=test.

Largest feature deviations: spectral_rolloff z=-1.55; zero_crossing_rate z=-1.31; spectral_centroid z=-1.30; autocorrelation_lag10 z=+1.27; dominant_frequency z=-1.22.

Top reconstruction-error intervals: 40–44s (error 0.090138); 48–52s (error 0.082661); 36–40s (error 0.080149). Coverage: 448/479 frames; tail omitted.

Feature chart: `74_feature_deviations.png`; chunk plot: `74_chunk_errors.png`; waveform: `74_waveform.png`.

### seq_id 13 (label=1)

Model results: Isolation Forest: pred=0, score=-0.1151, split=test, One-Class SVM: pred=0, score=-1.5479, split=test, Autoencoder: pred=0, score=0.075928, split=test, Deep SVDD: pred=0, score=0.0047099, split=test.

Largest feature deviations: spectral_rolloff z=-1.55; zero_crossing_rate z=-1.33; spectral_centroid z=-1.24; autocorrelation_lag1 z=+1.08; max z=-1.01.

Top reconstruction-error intervals: 36–40s (error 0.077676); 44–48s (error 0.075394); 52–56s (error 0.074714). Coverage: 448/479 frames; tail omitted.

Feature chart: `13_feature_deviations.png`; chunk plot: `13_chunk_errors.png`; waveform: `13_waveform.png`.

## Files

`model_comparison.csv` and `model_comparison.png`; `false_positive_negative_summary.png`; per-model confusion matrices; `false_positives_and_negatives.csv`; `test_predictions_joined.csv`; per-recording feature and chunk CSV/PNG files; optional raw waveform PNGs.
