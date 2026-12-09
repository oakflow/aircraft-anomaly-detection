import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (precision_score, recall_score, f1_score, accuracy_score,
                             roc_auc_score, average_precision_score, confusion_matrix)
from ae import Autoencoder

# ------------------ settings ------------------

LATENT_SIZE = 128 # this was the winner of the tuning grid
RUN_TEST = False # final evaluation
BATCH_SIZE = 512

root = Path(__file__).resolve().parents[3]
FEATURE_SET = "v1"
FEATURES_DIR = root / "data" / "processed" / FEATURE_SET
spec_dir = root / 'data' / 'spectrograms'
model_path = root / 'models' / 'shared' / 'autoencoder_latent128.pt'
results_dir = root / 'results' / 'autoencoder'
results_dir.mkdir(parents=True, exist_ok=True)

device = 'cuda' if torch.cuda.is_available() else 'cpu'


# ------------------ load model and data ------------------

model = Autoencoder(LATENT_SIZE).to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

valid_chunks = np.load(spec_dir / 'valid_chunks.npy')
valid_seq_ids = np.load(spec_dir / 'valid_seq_ids.npy')
mean, std = np.load(spec_dir / 'norm_stats.npy')
valid_chunks = (valid_chunks - mean) / std # same normalization as training

labels = pd.read_csv(FEATURES_DIR / 'validation_features.csv')
y = labels['anomaly'].to_numpy()
rule_flag = ((labels['is_constant'] == 1) | (labels['is_stuck'] == 1)).to_numpy()


# ------------------ reconstruction error per chunk ------------------

chunk_errors = []

with torch.no_grad():
    for start in range(0, len(valid_chunks), BATCH_SIZE):
        batch = torch.from_numpy(valid_chunks[start:start + BATCH_SIZE]).unsqueeze(1).to(device)
        rebuilt = model(batch)
        # mean squared error of each chunk, one number per chunk
        errors = ((rebuilt - batch) ** 2).mean(dim=(1, 2, 3))
        for e in errors.cpu().numpy():
            chunk_errors.append(e)

chunk_errors = np.array(chunk_errors)

# group the chunk errors by recording, (594, 14)
n_recordings = len(labels)
errors_by_recording = []
for seq_id in range(n_recordings):
    errors_by_recording.append(chunk_errors[valid_seq_ids == seq_id])
errors_by_recording = np.array(errors_by_recording)

# recording score is the avg of its 3 worst chunks, where higher score = more anomalous
# top3 beat worst chunk slightly but consistently in the tuning grid
scores = []
for row in errors_by_recording:
    worst_three = np.sort(row)[-3:]
    scores.append(np.mean(worst_three))
scores = np.array(scores)


# ------------------ same tune / test split as everyone ------------------

all_idx = np.arange(n_recordings)
tune_idx, test_idx = train_test_split(all_idx, test_size=0.5, stratify=y, random_state=42)


def scores_with_rule(s, flagged):
    """
    Rule layer for threshold-free metrics:
    push rule-flagged recordings above every other score
    """
    s = s.copy()
    s[flagged] = s.max() + 1
    return s


def pick_threshold(s, labels_part):
    """
    Try every score as a cut-off, keep the one with the best F1
    """
    best_t = None
    best_f1 = -1
    for t in np.unique(s):
        pred = (s >= t).astype(int)
        f1 = f1_score(labels_part, pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t = t
    return best_t


def evaluate(s, idx_fit, idx_eval, use_rule):
    """
    Pick the threshold on idx_fit, measure on idx_eval
    """
    if use_rule:
        s = scores_with_rule(s, rule_flag)

    t = pick_threshold(s[idx_fit], y[idx_fit])
    pred = (s[idx_eval] >= t).astype(int)
    true = y[idx_eval]

    return {
        'accuracy': accuracy_score(true, pred),
        'precision': precision_score(true, pred, zero_division=0),
        'recall': recall_score(true, pred, zero_division=0),
        'f1': f1_score(true, pred, zero_division=0),
        'roc_auc': roc_auc_score(true, s[idx_eval]),
        'pr_auc': average_precision_score(true, s[idx_eval]),
        'threshold': t,
        'pred': pred
    }


# ------------------ 5 fold cross validation on tune half ------------------

folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
metric_names = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'pr_auc']

for use_rule in [False, True]:
    per_fold = {}
    for name in metric_names:
        per_fold[name] = []

    for fit_pos, eval_pos in folds.split(tune_idx, y[tune_idx]):
        result = evaluate(scores, tune_idx[fit_pos], tune_idx[eval_pos], use_rule)
        for name in metric_names:
            per_fold[name].append(result[name])

    label = 'with rule' if use_rule else 'no rule  '
    line = f"CV {label}:"
    for name in metric_names:
        line += f"  {name} {np.mean(per_fold[name]):.3f}±{np.std(per_fold[name]):.3f}"
    print(line)


if RUN_TEST:
    for use_rule in [False, True]:
        result = evaluate(scores, tune_idx, test_idx, use_rule)
        label = 'with rule' if use_rule else 'no rule  '
        print(f"TEST {label}:  accuracy {result['accuracy']:.3f}  precision {result['precision']:.3f}  recall {result['recall']:.3f}"
              f"  f1 {result['f1']:.3f}  roc_auc {result['roc_auc']:.3f}  pr_auc {result['pr_auc']:.3f}")
        print(confusion_matrix(y[test_idx], result['pred']))


# ------------------ save the shared results CSV ------------------
split = np.array(['tune'] * n_recordings, dtype=object)
split[test_idx] = 'test'

for use_rule, suffix in [(False, 'no_rule'), (True, 'rule')]:
    if use_rule:
        s = scores_with_rule(scores, rule_flag)
    else:
        s = scores

    # threshold picked on the tune half only, same as the test evaluation above
    t = pick_threshold(s[tune_idx], y[tune_idx])
    predictions = (s >= t).astype(int)

    results = pd.DataFrame({
        'seq_id': labels['seq_id'],
        'anomaly': y,
        'score': scores, # top3, higher = more anomalous
        'prediction': predictions,
        'split': split
    })
    results.to_csv(results_dir / f'autoencoder_results_{suffix}.csv', index=False)

    # confusion matrix on the test half
    cm = confusion_matrix(y[test_idx], predictions[test_idx], labels=[0, 1])
    ConfusionMatrixDisplay(cm, display_labels=['Normal', 'Anomaly']).plot(cmap='Blues')
    title = 'Autoencoder with the rule' if use_rule else 'Autoencoder without the rule'
    plt.title(title + ' (test half)')
    plt.savefig(results_dir / f'autoencoder_confusion_matrix_{suffix}.png', dpi=300, bbox_inches='tight')
    plt.close()

# per chunk errors (594 x 14) for the explainability module, which 4s were worst
np.save(results_dir / 'autoencoder_chunk_errors.npy', errors_by_recording)

print("saved autoencoder results CSVs, confusion matrices and chunk errors in results/")