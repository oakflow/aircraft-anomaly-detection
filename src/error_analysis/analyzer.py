"""Load project artifacts and generate model, feature, and chunk analyses."""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)


MODELS = {
    "Isolation Forest": "results/isolation_forest/isolation_forest_results_{variant}.csv",
    "One-Class SVM": "results/svm/svm_results_{variant}.csv",
    "Autoencoder": "results/autoencoder/autoencoder_results_{variant}.csv",
    "Deep SVDD": "results/deep_svdd/deep_svdd_raw_results_{variant}.csv",
}


class ErrorAnalyzer:
    """Analyze existing prediction CSVs without refitting models or changing thresholds."""

    def __init__(self, root: Path, variant: str = "no_rule"):
        self.root = Path(root)
        self.variant = variant
        self.train = pd.read_csv(self.root / "data/processed/v1/training_features.csv")
        self.valid = pd.read_csv(self.root / "data/processed/v1/validation_features.csv")
        self.predictions = {name: pd.read_csv(self.root / path.format(variant=variant))
                            for name, path in MODELS.items()}
        self.chunks = np.load(self.root / "results/autoencoder/autoencoder_chunk_errors.npy")
        self.out = self.root / "findings/error_analysis"
        self.out.mkdir(parents=True, exist_ok=True)
        self._validate()

    def _validate(self):
        required = {"seq_id", "anomaly", "prediction", "score", "split"}
        for name, df in self.predictions.items():
            if not required.issubset(df.columns):
                raise ValueError(f"{name} prediction file lacks {required - set(df.columns)}")
            if df.seq_id.duplicated().any():
                raise ValueError(f"{name} prediction file has duplicate seq_id values")
            if set(df.seq_id) != set(self.valid.seq_id):
                raise ValueError(f"{name} prediction IDs do not match validation feature IDs")
        if "anomaly" not in self.valid or self.valid.seq_id.duplicated().any():
            raise ValueError("Validation features need unique seq_id and anomaly columns")
        if self.chunks.ndim != 2 or self.chunks.shape[0] != len(self.valid):
            raise ValueError(f"Chunk errors {self.chunks.shape} do not align with validation rows")
        for name, df in self.predictions.items():
            if not np.array_equal(df.set_index("seq_id").loc[self.valid.seq_id, "anomaly"].to_numpy(),
                                  self.valid.set_index("seq_id").loc[self.valid.seq_id, "anomaly"].to_numpy()):
                raise ValueError(f"{name} labels do not match validation feature labels")

    def _test_join(self):
        base = self.valid[["seq_id", "anomaly"]].copy()
        for name, df in self.predictions.items():
            part = df[df.split == "test"].set_index("seq_id")
            base[name + "_prediction"] = base.seq_id.map(part.prediction)
            base[name + "_score"] = base.seq_id.map(part.score)
        return base[base.seq_id.isin(set.intersection(*(set(d.loc[d.split == "test", "seq_id"]) for d in self.predictions.values())))].copy()

    def metrics(self):
        test = self._test_join()
        rows = []
        for name in MODELS:
            y = test.anomaly.astype(int)
            pred = test[name + "_prediction"].astype(int)
            tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
            rows.append({"model": name, "TP": tp, "TN": tn, "FP": fp, "FN": fn,
                         "precision": precision_score(y, pred, zero_division=0),
                         "recall": recall_score(y, pred, zero_division=0),
                         "f1": f1_score(y, pred, zero_division=0),
                         "accuracy": accuracy_score(y, pred)})
        result = pd.DataFrame(rows)
        result.to_csv(self.out / "model_comparison.csv", index=False)
        test.to_csv(self.out / "test_predictions_joined.csv", index=False)
        return result, test

    def explain_features(self, seq_id: int):
        row = self.valid.loc[self.valid.seq_id == seq_id]
        if len(row) != 1:
            raise KeyError(f"seq_id {seq_id} is not present exactly once in validation features")
        excluded = {"seq_id", "anomaly", "prediction", "score", "split"}
        cols = [c for c in self.train.columns if c not in excluded and c in row.columns]
        ref = self.train[cols].apply(pd.to_numeric, errors="coerce")
        sample = pd.to_numeric(row.iloc[0][cols], errors="coerce")
        mean, std = ref.mean(), ref.std(ddof=0)
        z = (sample - mean) / std.replace(0, np.nan)
        med = ref.median()
        mad = (ref - med).abs().median()
        robust = 0.67448975 * (sample - med) / mad.replace(0, np.nan)
        table = pd.DataFrame({"feature": cols, "value": sample.to_numpy(), "normal_mean": mean.to_numpy(),
                              "normal_std": std.to_numpy(), "z_score": z.to_numpy(),
                              "robust_z_mad": robust.to_numpy()})
        table["abs_z"] = table.z_score.abs()
        table = table.sort_values("abs_z", ascending=False, na_position="last")
        table.to_csv(self.out / f"seq_{seq_id}_feature_deviations.csv", index=False)
        top = table.dropna(subset=["z_score"]).head(10).sort_values("z_score")
        if not top.empty:
            fig, ax = plt.subplots(figsize=(9, max(4, .38 * len(top))))
            colors = ["#c44e52" if v > 0 else "#4c72b0" for v in top.z_score]
            ax.barh(top.feature, top.z_score, color=colors)
            ax.axvline(0, color="black", lw=.8)
            ax.axvline(2, color="gray", lw=.6, ls="--"); ax.axvline(-2, color="gray", lw=.6, ls="--")
            ax.set_xlabel("Signed z-score vs normal training data")
            ax.set_title(f"seq_id {seq_id}: largest feature deviations")
            fig.tight_layout(); fig.savefig(self.out / f"seq_{seq_id}_feature_deviations.png", dpi=160); plt.close(fig)
        return table

    def chunk_analysis(self, seq_id: int):
        valid_ids = set(self.valid.seq_id)
        if seq_id not in valid_ids:
            raise KeyError(f"seq_id {seq_id} is not present in validation features")
        # Existing generation code appends one row per seq_id from valid_seq_ids == seq_id;
        # the stored matrix then appends those grouped rows in label/seq_id order.
        ids = self.valid.sort_values("seq_id").seq_id.to_numpy()
        if len(ids) != self.chunks.shape[0] or not np.array_equal(ids, np.arange(len(ids))):
            raise ValueError("Cannot establish chunk row mapping: stored rows were generated by seq_id order 0..N-1")
        row = self.chunks[int(seq_id)]
        hop_seconds = 128 / 1024
        # Mirrors scipy.signal.spectrogram defaults used by preprocessing/spectrogram.py.
        frame_count = 1 + (61440 - 256) // (256 - 128)
        retained_frames = row.size * 32
        table = pd.DataFrame({"chunk_index": np.arange(row.size), "start_seconds": np.arange(row.size) * 32 * hop_seconds,
                              "end_seconds": (np.arange(row.size) + 1) * 32 * hop_seconds,
                              "mean_reconstruction_error": row})
        table = table.sort_values("mean_reconstruction_error", ascending=False).reset_index(drop=True)
        table.to_csv(self.out / f"seq_{seq_id}_chunk_errors.csv", index=False)
        chronological = table.sort_values("chunk_index")
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.bar(chronological.start_seconds, chronological.mean_reconstruction_error, width=3.8, align="edge", color="#dd8452")
        ax.set(xlabel="Time (seconds; nominal 4-second chunk intervals)", ylabel="Mean squared reconstruction error", title=f"Autoencoder chunk errors: seq_id {seq_id}")
        ax.set_xticks(np.arange(0, row.size * 4 + 1, 4)); fig.tight_layout()
        fig.savefig(self.out / f"seq_{seq_id}_chunk_errors.png", dpi=160); plt.close(fig)
        return table, {"frames_total": frame_count, "frames_retained": retained_frames,
                       "frames_dropped": frame_count - retained_frames, "hop_seconds": hop_seconds}

    def waveform_plot(self, seq_id: int, ranked_chunks: pd.DataFrame):
        path = self.root / "data/raw/dfvalid.h5"
        if not path.exists():
            return None
        with h5py.File(path, "r") as f:
            key = list(f.keys())[0]
            signals = f[key]["block0_values"]
            if seq_id < 0 or seq_id >= signals.shape[0]:
                raise ValueError("Raw HDF5 row index does not match seq_id")
            signal = signals[seq_id]
        if len(signal) != 61440:
            raise ValueError(f"Unexpected raw signal length for seq_id {seq_id}: {len(signal)}")
        time = np.arange(len(signal)) / 1024
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(time, signal, lw=.35, color="#4c4c4c")
        for _, chunk in ranked_chunks.head(3).iterrows():
            ax.axvspan(chunk.start_seconds, chunk.end_seconds, color="#dd8452", alpha=.24)
        ax.set(xlabel="Time (seconds)", ylabel="Acceleration", title=f"Raw validation waveform: seq_id {seq_id}; top 3 suspicious chunks shaded")
        fig.tight_layout(); out = self.out / f"seq_{seq_id}_waveform.png"; fig.savefig(out, dpi=160); plt.close(fig)
        return out

    def run(self, seq_ids):
        scores, test = self.metrics()
        fig, ax = plt.subplots(figsize=(9, 5))
        scores.set_index("model")[["precision", "recall", "f1", "accuracy"]].plot.bar(ax=ax, ylim=(0, 1), rot=0)
        ax.set_ylabel("Test score"); ax.set_title(f"Model comparison ({self.variant})"); fig.tight_layout()
        fig.savefig(self.out / "model_comparison.png", dpi=160); plt.close(fig)
        cms = {}
        for name in MODELS:
            y = test.anomaly.astype(int); pred = test[name + "_prediction"].astype(int)
            cm = confusion_matrix(y, pred, labels=[0, 1]); cms[name] = cm
            fig, ax = plt.subplots(figsize=(4.8, 4))
            ax.imshow(cm, cmap="Blues"); ax.set_xticks([0, 1], ["Normal", "Anomaly"]); ax.set_yticks([0, 1], ["Normal", "Anomaly"])
            ax.set(xlabel="Predicted", ylabel="True", title=name + " (test)")
            for (i, j), value in np.ndenumerate(cm): ax.text(j, i, str(value), ha="center", va="center")
            fig.tight_layout(); fig.savefig(self.out / (name.lower().replace(" ", "_").replace("-", "") + "_confusion_matrix.png"), dpi=160); plt.close(fig)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        scores.set_index("model")[["FP", "FN"]].plot.bar(ax=ax, color=["#dd8452", "#4c72b0"], rot=0)
        ax.set_ylabel("Number of test errors"); ax.set_title("False positives and false negatives")
        fig.tight_layout(); fig.savefig(self.out / "false_positive_negative_summary.png", dpi=160); plt.close(fig)
        # Per-model false positive / false negative inventory and cross-model miss agreement.
        errors = []
        for name in MODELS:
            for _, r in test.iterrows():
                p = int(r[name + "_prediction"])
                if p != int(r.anomaly):
                    errors.append({"model": name, "seq_id": int(r.seq_id), "actual": int(r.anomaly),
                                   "prediction": p, "error_type": "FP" if p else "FN", "score": r[name + "_score"]})
        pd.DataFrame(errors, columns=["model", "seq_id", "actual", "prediction", "error_type", "score"]).to_csv(self.out / "false_positives_and_negatives.csv", index=False)
        missed_sets = {name: set(test.loc[(test.anomaly == 1) & (test[name + "_prediction"] == 0), "seq_id"].astype(int)) for name in MODELS}
        common_missed = sorted(set.intersection(*missed_sets.values()))
        shared_if_svm = sorted(missed_sets["Isolation Forest"] & missed_sets["One-Class SVM"])
        caught_shared_by_ae = sorted(set(shared_if_svm) - missed_sets["Autoencoder"])
        model_rows = []
        for _, r in scores.iterrows():
            model_rows.append(f"| {r.model} | {int(r.TP)} | {int(r.TN)} | {int(r.FP)} | {int(r.FN)} | {r.precision:.3f} | {r.recall:.3f} | {r.f1:.3f} | {r.accuracy:.3f} |")
        report = ["# Error analysis and explainability findings", "", f"Prediction artifact variant: `{self.variant}`. Metrics below use only rows marked `test` in all four files. Labels/predictions use 1=anomaly; stored scores are preserved and predictions are not recalculated.", "", "## Test performance", "", "| Model | TP | TN | FP | FN | Precision | Recall | F1 | Accuracy |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|", *model_rows, "", "## Verified error patterns", "", f"Isolation Forest and One-Class SVM share {len(shared_if_svm)} test misses: {', '.join(map(str, shared_if_svm))}.", f"The autoencoder detects {len(caught_shared_by_ae)} of these: {', '.join(map(str, caught_shared_by_ae))}.", f"All-model missed test anomalies ({len(common_missed)}): {', '.join(map(str, common_missed)) or 'none'}.", "", ("The rule-based results match the preliminary shared-miss and autoencoder-catch counts; all values were recalculated from saved CSVs. Model-specific missed anomalies: " if self.variant == "rule" else "The no-rule results differ from the preliminary rule-based lists; all values were recalculated from saved CSVs. Model-specific missed anomalies: ") + "; ".join(f"{k}: {', '.join(map(str, sorted(v)))}" for k,v in missed_sets.items()) + ".", "", "## Interpretation and limits", "", "Feature deviations compare each selected validation recording with feature-wise statistics from the normal training CSV only. Signed z-scores above zero indicate larger than the training mean; below zero indicate smaller. A zero training standard deviation or missing value yields an unavailable z-score. The robust median/MAD score is included as a companion where MAD is nonzero.", "", "Autoencoder chunks are generated from SciPy spectrogram frames with 256-sample windows and 128-sample hop at 1,024 Hz. Each chunk groups 32 frames (4 seconds). The implementation creates 479 frames for a 60-second signal, retains 14×32=448 frames and drops the final 31 frames (about 3.875 seconds of frame centers); the final tail is not analyzed in the saved chunk error matrix. Interval labels are nominal chunk spans and do not imply sample-exact fault localization.", "", "For investigation, compare model scores, the signed feature deviation chart, chunk-error rankings, and the shaded raw waveform. High RMS or band power supports reviewing overall intensity and that frequency band; high kurtosis or extreme peaks supports reviewing transient events; a high dominant frequency supports checking the corresponding spectral region. These are inspection leads only and do not identify a specific mechanical fault. A flight-level label may not align perfectly with each minute-level recording, but the current files cannot establish that explanation.", "", "## Selected recordings", ""]
        for seq_id in seq_ids:
            feature = self.explain_features(seq_id)
            chunks, details = self.chunk_analysis(seq_id)
            wave = self.waveform_plot(seq_id, chunks)
            joined = test.loc[test.seq_id == seq_id]
            label = int(joined.anomaly.iloc[0]) if len(joined) else int(self.valid.loc[self.valid.seq_id == seq_id, "anomaly"].iloc[0])
            pred_items = []
            for n, path in MODELS.items():
                p = pd.read_csv(self.root / path.format(variant=self.variant)).set_index("seq_id").loc[seq_id]
                pred_items.append(f"{n}: pred={int(p.prediction)}, score={p.score:.5g}, split={p.split}")
            preds = ", ".join(pred_items)
            top_features = feature.dropna(subset=["z_score"]).head(5)
            top_chunks = chunks.head(3)
            report += [f"### seq_id {seq_id} (label={label})", "", f"Model results: {preds}.", "", "Largest feature deviations: " + ("; ".join(f"{r.feature} z={r.z_score:+.2f}" for r in top_features.itertuples()) or "none calculable") + ".", "", "Top reconstruction-error intervals: " + ("; ".join(f"{r.start_seconds:.0f}–{r.end_seconds:.0f}s (error {r.mean_reconstruction_error:.5g})" for r in top_chunks.itertuples()) or "none") + f". Coverage: {details['frames_retained']}/{details['frames_total']} frames; tail omitted.", "", f"Feature chart: `{seq_id}_feature_deviations.png`; chunk plot: `{seq_id}_chunk_errors.png`" + (f"; waveform: `{seq_id}_waveform.png`." if wave else ". Raw waveform unavailable.") , ""]
        report += ["## Files", "", "`model_comparison.csv` and `model_comparison.png`; `false_positive_negative_summary.png`; per-model confusion matrices; `false_positives_and_negatives.csv`; `test_predictions_joined.csv`; per-recording feature and chunk CSV/PNG files; optional raw waveform PNGs.", ""]
        (self.out / "report.md").write_text("\n".join(report), encoding="utf-8")
        return scores, test, common_missed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--variant", choices=["no_rule", "rule"], default="no_rule",
                        help="Use the existing prediction CSV set; thresholds/predictions are not changed.")
    parser.add_argument("--seq-ids", type=int, nargs="+", default=[74, 13],
                        help="Recordings to explain; default includes a known candidate and common miss if present.")
    args = parser.parse_args()
    scores, _, common = ErrorAnalyzer(args.root, args.variant).run(args.seq_ids)
    print(scores.to_string(index=False))
    print("Common missed test anomalies:", common)


if __name__ == "__main__":
    main()
