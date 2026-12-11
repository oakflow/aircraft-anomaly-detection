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

The preliminary shared-miss and autoencoder-catch lists do not exactly match the checked prediction CSVs. The numbers above are recalculated from the selected variant. Model-specific missed anomalies: Isolation Forest: 13, 58, 69, 74, 75, 76, 100, 102, 111, 118, 126, 175, 191, 197, 209, 242, 244, 249, 269, 272, 286, 294, 305, 320, 323, 366, 370, 402, 407, 414, 480, 483, 513, 551, 557, 569, 571; One-Class SVM: 13, 74, 75, 76, 100, 102, 111, 126, 175, 191, 197, 209, 244, 249, 286, 294, 320, 323, 366, 402, 483, 569, 571; Autoencoder: 13, 42, 76, 111, 112, 126, 198, 199, 244, 294, 320, 323, 371, 400, 402, 406, 407, 483, 537, 571; Deep SVDD: 13, 58, 69, 74, 75, 76, 77, 98, 100, 102, 111, 112, 118, 126, 175, 191, 197, 198, 209, 242, 244, 249, 272, 286, 294, 303, 305, 320, 323, 366, 370, 400, 402, 407, 414, 480, 483, 513, 551, 557, 569, 571.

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

### seq_id 75 (label=1)

Model results: Isolation Forest: pred=0, score=-0.10487, split=test, One-Class SVM: pred=0, score=-2.3179, split=test, Autoencoder: pred=1, score=0.080469, split=test, Deep SVDD: pred=0, score=0.016772, split=test.

Largest feature deviations: mean z=-2.68; below_1hz_power z=+2.37; skewness z=+1.75; 1_2hz_power z=+1.61; kurtosis z=+0.96.

Top reconstruction-error intervals: 52–56s (error 0.082313); 36–40s (error 0.0815); 32–36s (error 0.077593). Coverage: 448/479 frames; tail omitted.

Feature chart: `75_feature_deviations.png`; chunk plot: `75_chunk_errors.png`; waveform: `75_waveform.png`.

### seq_id 100 (label=1)

Model results: Isolation Forest: pred=0, score=-0.072014, split=test, One-Class SVM: pred=0, score=-0.17433, split=test, Autoencoder: pred=1, score=0.081711, split=test, Deep SVDD: pred=0, score=0.0048262, split=test.

Largest feature deviations: autocorrelation_lag10 z=+2.53; zero_crossing_rate z=-1.91; spectral_entropy z=-1.74; spectral_centroid z=-1.60; autocorrelation_lag1 z=+1.28.

Top reconstruction-error intervals: 8–12s (error 0.082929); 0–4s (error 0.081663); 28–32s (error 0.080542). Coverage: 448/479 frames; tail omitted.

Feature chart: `100_feature_deviations.png`; chunk plot: `100_chunk_errors.png`; waveform: `100_waveform.png`.

### seq_id 175 (label=1)

Model results: Isolation Forest: pred=0, score=-0.11215, split=test, One-Class SVM: pred=0, score=-1.5474, split=test, Autoencoder: pred=1, score=0.080281, split=test, Deep SVDD: pred=0, score=0.0049128, split=test.

Largest feature deviations: spectral_rolloff z=-1.50; skewness z=-1.23; dominant_frequency z=-1.22; autocorrelation_lag10 z=+1.20; spectral_centroid z=-1.18.

Top reconstruction-error intervals: 48–52s (error 0.082243); 28–32s (error 0.080906); 0–4s (error 0.077693). Coverage: 448/479 frames; tail omitted.

Feature chart: `175_feature_deviations.png`; chunk plot: `175_chunk_errors.png`; waveform: `175_waveform.png`.

### seq_id 249 (label=1)

Model results: Isolation Forest: pred=0, score=-0.13108, split=test, One-Class SVM: pred=0, score=-1.7424, split=test, Autoencoder: pred=1, score=0.080801, split=test, Deep SVDD: pred=0, score=0.0093228, split=test.

Largest feature deviations: mean z=-3.10; skewness z=-1.09; max z=-0.90; spectral_entropy z=+0.72; dominant_frequency z=-0.69.

Top reconstruction-error intervals: 28–32s (error 0.081676); 48–52s (error 0.080861); 32–36s (error 0.079865). Coverage: 448/479 frames; tail omitted.

Feature chart: `249_feature_deviations.png`; chunk plot: `249_chunk_errors.png`; waveform: `249_waveform.png`.

### seq_id 366 (label=1)

Model results: Isolation Forest: pred=0, score=-0.081846, split=test, One-Class SVM: pred=0, score=-0.31689, split=test, Autoencoder: pred=1, score=0.082668, split=test, Deep SVDD: pred=0, score=0.0047717, split=test.

Largest feature deviations: spectral_entropy z=-2.06; zero_crossing_rate z=-1.71; spectral_rolloff z=-1.70; autocorrelation_lag10 z=+1.70; spectral_centroid z=-1.35.

Top reconstruction-error intervals: 8–12s (error 0.085808); 4–8s (error 0.083176); 0–4s (error 0.079019). Coverage: 448/479 frames; tail omitted.

Feature chart: `366_feature_deviations.png`; chunk plot: `366_chunk_errors.png`; waveform: `366_waveform.png`.

### seq_id 569 (label=1)

Model results: Isolation Forest: pred=0, score=-0.047113, split=test, One-Class SVM: pred=0, score=-0.21756, split=test, Autoencoder: pred=1, score=0.081297, split=test, Deep SVDD: pred=0, score=0.013251, split=test.

Largest feature deviations: mean z=-4.83; below_1hz_power z=+2.09; 1_2hz_power z=+1.75; min z=-1.64; skewness z=-1.30.

Top reconstruction-error intervals: 48–52s (error 0.08235); 32–36s (error 0.081434); 44–48s (error 0.080108). Coverage: 448/479 frames; tail omitted.

Feature chart: `569_feature_deviations.png`; chunk plot: `569_chunk_errors.png`; waveform: `569_waveform.png`.

### seq_id 76 (label=1)

Model results: Isolation Forest: pred=0, score=-0.085932, split=test, One-Class SVM: pred=0, score=-0.37852, split=test, Autoencoder: pred=0, score=0.075667, split=test, Deep SVDD: pred=0, score=0.0044295, split=test.

Largest feature deviations: skewness z=-1.89; zero_crossing_rate z=-1.71; spectral_entropy z=-1.52; spectral_rolloff z=-1.50; spectral_centroid z=-1.42.

Top reconstruction-error intervals: 4–8s (error 0.076524); 0–4s (error 0.075392); 48–52s (error 0.075085). Coverage: 448/479 frames; tail omitted.

Feature chart: `76_feature_deviations.png`; chunk plot: `76_chunk_errors.png`; waveform: `76_waveform.png`.

### seq_id 111 (label=1)

Model results: Isolation Forest: pred=0, score=-0.10294, split=test, One-Class SVM: pred=0, score=-1.0268, split=test, Autoencoder: pred=0, score=0.076671, split=test, Deep SVDD: pred=0, score=0.0040617, split=test.

Largest feature deviations: spectral_rolloff z=-1.49; zero_crossing_rate z=-1.42; spectral_centroid z=-1.42; dominant_frequency z=-1.22; autocorrelation_lag1 z=+1.12.

Top reconstruction-error intervals: 52–56s (error 0.078015); 44–48s (error 0.076206); 48–52s (error 0.075792). Coverage: 448/479 frames; tail omitted.

Feature chart: `111_feature_deviations.png`; chunk plot: `111_chunk_errors.png`; waveform: `111_waveform.png`.

### seq_id 126 (label=1)

Model results: Isolation Forest: pred=0, score=-0.11388, split=test, One-Class SVM: pred=0, score=-0.99047, split=test, Autoencoder: pred=0, score=0.078366, split=test, Deep SVDD: pred=0, score=0.004274, split=test.

Largest feature deviations: spectral_rolloff z=-1.96; zero_crossing_rate z=-1.44; spectral_entropy z=-1.27; spectral_centroid z=-1.22; autocorrelation_lag1 z=+1.11.

Top reconstruction-error intervals: 52–56s (error 0.080743); 48–52s (error 0.07968); 0–4s (error 0.074674). Coverage: 448/479 frames; tail omitted.

Feature chart: `126_feature_deviations.png`; chunk plot: `126_chunk_errors.png`; waveform: `126_waveform.png`.

### seq_id 191 (label=1)

Model results: Isolation Forest: pred=0, score=-0.08515, split=test, One-Class SVM: pred=0, score=-0.78163, split=test, Autoencoder: pred=1, score=0.0791, split=test, Deep SVDD: pred=0, score=0.0046147, split=test.

Largest feature deviations: autocorrelation_lag10 z=+1.91; spectral_entropy z=-1.53; zero_crossing_rate z=-1.53; spectral_centroid z=-1.32; dominant_frequency z=-1.22.

Top reconstruction-error intervals: 28–32s (error 0.07989); 16–20s (error 0.079575); 4–8s (error 0.077835). Coverage: 448/479 frames; tail omitted.

Feature chart: `191_feature_deviations.png`; chunk plot: `191_chunk_errors.png`; waveform: `191_waveform.png`.

### seq_id 197 (label=1)

Model results: Isolation Forest: pred=0, score=-0.11751, split=test, One-Class SVM: pred=0, score=-1.4248, split=test, Autoencoder: pred=1, score=0.079241, split=test, Deep SVDD: pred=0, score=0.0042163, split=test.

Largest feature deviations: spectral_rolloff z=-1.49; spectral_centroid z=-1.34; zero_crossing_rate z=-1.26; skewness z=+1.10; autocorrelation_lag1 z=+1.05.

Top reconstruction-error intervals: 4–8s (error 0.080116); 8–12s (error 0.079998); 0–4s (error 0.07761). Coverage: 448/479 frames; tail omitted.

Feature chart: `197_feature_deviations.png`; chunk plot: `197_chunk_errors.png`; waveform: `197_waveform.png`.

### seq_id 209 (label=1)

Model results: Isolation Forest: pred=0, score=-0.13551, split=test, One-Class SVM: pred=0, score=-1.6198, split=test, Autoencoder: pred=1, score=0.079324, split=test, Deep SVDD: pred=0, score=0.01137, split=test.

Largest feature deviations: mean z=-3.27; skewness z=-1.13; max z=-0.87; dominant_frequency z=-0.69; peak_to_peak z=-0.61.

Top reconstruction-error intervals: 8–12s (error 0.079919); 48–52s (error 0.079396); 36–40s (error 0.078656). Coverage: 448/479 frames; tail omitted.

Feature chart: `209_feature_deviations.png`; chunk plot: `209_chunk_errors.png`; waveform: `209_waveform.png`.

### seq_id 244 (label=1)

Model results: Isolation Forest: pred=0, score=-0.11955, split=test, One-Class SVM: pred=0, score=-4.5198, split=test, Autoencoder: pred=0, score=0.077677, split=test, Deep SVDD: pred=0, score=0.011056, split=test.

Largest feature deviations: 1_2hz_power z=+2.02; mean z=-1.72; below_1hz_power z=+0.97; spectral_centroid z=-0.85; 16_32hz_power z=+0.70.

Top reconstruction-error intervals: 32–36s (error 0.078635); 40–44s (error 0.077255); 48–52s (error 0.077141). Coverage: 448/479 frames; tail omitted.

Feature chart: `244_feature_deviations.png`; chunk plot: `244_chunk_errors.png`; waveform: `244_waveform.png`.

### seq_id 286 (label=1)

Model results: Isolation Forest: pred=0, score=-0.092036, split=test, One-Class SVM: pred=0, score=-0.91119, split=test, Autoencoder: pred=1, score=0.079014, split=test, Deep SVDD: pred=0, score=0.0044236, split=test.

Largest feature deviations: autocorrelation_lag10 z=+1.59; zero_crossing_rate z=-1.52; spectral_centroid z=-1.39; spectral_entropy z=-1.23; dominant_frequency z=-1.22.

Top reconstruction-error intervals: 36–40s (error 0.079503); 0–4s (error 0.079181); 4–8s (error 0.078357). Coverage: 448/479 frames; tail omitted.

Feature chart: `286_feature_deviations.png`; chunk plot: `286_chunk_errors.png`; waveform: `286_waveform.png`.

### seq_id 294 (label=1)

Model results: Isolation Forest: pred=0, score=-0.11695, split=test, One-Class SVM: pred=0, score=-1.3942, split=test, Autoencoder: pred=0, score=0.076794, split=test, Deep SVDD: pred=0, score=0.0044658, split=test.

Largest feature deviations: spectral_rolloff z=-1.55; zero_crossing_rate z=-1.43; spectral_centroid z=-1.33; autocorrelation_lag1 z=+1.12; max z=-1.03.

Top reconstruction-error intervals: 4–8s (error 0.077818); 40–44s (error 0.076405); 36–40s (error 0.076159). Coverage: 448/479 frames; tail omitted.

Feature chart: `294_feature_deviations.png`; chunk plot: `294_chunk_errors.png`; waveform: `294_waveform.png`.

### seq_id 320 (label=1)

Model results: Isolation Forest: pred=0, score=-0.11582, split=test, One-Class SVM: pred=0, score=-1.526, split=test, Autoencoder: pred=0, score=0.076356, split=test, Deep SVDD: pred=0, score=0.0044142, split=test.

Largest feature deviations: spectral_rolloff z=-1.55; zero_crossing_rate z=-1.27; spectral_centroid z=-1.17; spectral_entropy z=-1.08; autocorrelation_lag1 z=+1.06.

Top reconstruction-error intervals: 28–32s (error 0.076947); 40–44s (error 0.076606); 52–56s (error 0.075517). Coverage: 448/479 frames; tail omitted.

Feature chart: `320_feature_deviations.png`; chunk plot: `320_chunk_errors.png`; waveform: `320_waveform.png`.

### seq_id 323 (label=1)

Model results: Isolation Forest: pred=0, score=-0.12068, split=test, One-Class SVM: pred=0, score=-1.6791, split=test, Autoencoder: pred=0, score=0.077387, split=test, Deep SVDD: pred=0, score=0.0044487, split=test.

Largest feature deviations: spectral_rolloff z=-1.47; spectral_centroid z=-1.25; zero_crossing_rate z=-1.25; autocorrelation_lag1 z=+1.06; max z=-1.03.

Top reconstruction-error intervals: 12–16s (error 0.078476); 20–24s (error 0.077988); 32–36s (error 0.075695). Coverage: 448/479 frames; tail omitted.

Feature chart: `323_feature_deviations.png`; chunk plot: `323_chunk_errors.png`; waveform: `323_waveform.png`.

### seq_id 402 (label=1)

Model results: Isolation Forest: pred=0, score=-0.11632, split=test, One-Class SVM: pred=0, score=-1.2974, split=test, Autoencoder: pred=0, score=0.075369, split=test, Deep SVDD: pred=0, score=0.0043301, split=test.

Largest feature deviations: spectral_rolloff z=-1.55; zero_crossing_rate z=-1.37; spectral_centroid z=-1.28; autocorrelation_lag1 z=+1.08; max z=-1.02.

Top reconstruction-error intervals: 28–32s (error 0.075743); 52–56s (error 0.075299); 48–52s (error 0.075064). Coverage: 448/479 frames; tail omitted.

Feature chart: `402_feature_deviations.png`; chunk plot: `402_chunk_errors.png`; waveform: `402_waveform.png`.

### seq_id 483 (label=1)

Model results: Isolation Forest: pred=0, score=-0.10534, split=test, One-Class SVM: pred=0, score=-1.2685, split=test, Autoencoder: pred=0, score=0.077589, split=test, Deep SVDD: pred=0, score=0.0041754, split=test.

Largest feature deviations: spectral_centroid z=-1.49; zero_crossing_rate z=-1.36; dominant_frequency z=-1.22; spectral_rolloff z=-1.16; autocorrelation_lag10 z=+1.16.

Top reconstruction-error intervals: 0–4s (error 0.078682); 4–8s (error 0.077128); 48–52s (error 0.076956). Coverage: 448/479 frames; tail omitted.

Feature chart: `483_feature_deviations.png`; chunk plot: `483_chunk_errors.png`; waveform: `483_waveform.png`.

### seq_id 571 (label=1)

Model results: Isolation Forest: pred=0, score=-0.12564, split=test, One-Class SVM: pred=0, score=-1.807, split=test, Autoencoder: pred=0, score=0.077462, split=test, Deep SVDD: pred=0, score=0.0045135, split=test.

Largest feature deviations: spectral_rolloff z=-1.19; skewness z=-1.19; zero_crossing_rate z=-1.13; spectral_centroid z=-1.10; max z=-1.02.

Top reconstruction-error intervals: 20–24s (error 0.077682); 4–8s (error 0.077394); 28–32s (error 0.077309). Coverage: 448/479 frames; tail omitted.

Feature chart: `571_feature_deviations.png`; chunk plot: `571_chunk_errors.png`; waveform: `571_waveform.png`.

## Files

`model_comparison.csv` and `model_comparison.png`; `false_positive_negative_summary.png`; per-model confusion matrices; `false_positives_and_negatives.csv`; `test_predictions_joined.csv`; per-recording feature and chunk CSV/PNG files; optional raw waveform PNGs.
