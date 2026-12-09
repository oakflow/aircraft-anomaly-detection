import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import mlflow
from torch.utils.data import TensorDataset, DataLoader
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, 
                             accuracy_score)
from deep_learning.autoencoder.ae import Autoencoder

# ------------------ settings ------------------

LATENT_SIZES = [256, 512] # one trained model per value
SCORING_METHODS = ['max', 'top3'] # how 14 chunk errors become 1 score

SEED = 42
VAL_FRAC = 0.1
BATCH_SIZE = 128
EPOCHS = 20
LEARNING_RATE = 1e-3

root = Path(__file__).resolve().parents[3]
FEATURE_SET = "v1"
FEATURES_DIR = root / "data" / "processed" / FEATURE_SET
spec_dir = root / 'data' / 'spectrograms'
model_dir = root / 'models' / 'personal'
model_dir.mkdir(parents=True, exist_ok=True)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print("device:", device)

# run records go in mlflow.db, saved files (models, plots) in mlruns/, both at the repo root
mlflow.set_tracking_uri(f"sqlite:///{root / 'mlflow.db'}")
experiment_name = 'autoencoder-tuning'
if mlflow.get_experiment_by_name(experiment_name) is None:
    mlflow.create_experiment(experiment_name, artifact_location=(root / 'mlruns').as_uri())
mlflow.set_experiment(experiment_name)


# ------------------ data, loaded once ------------------

mean, std = np.load(spec_dir / 'norm_stats.npy')

train_chunks = np.load(spec_dir / 'train_chunks.npy')
train_seq_ids = np.load(spec_dir / 'train_seq_ids.npy')
train_chunks = (train_chunks - mean) / std

rng = np.random.default_rng(SEED)
recording_ids = np.unique(train_seq_ids)
shuffled = rng.permutation(recording_ids)
val_recordings = shuffled[:int(len(recording_ids) * VAL_FRAC)]
is_val = np.isin(train_seq_ids, val_recordings)

fit_x = torch.from_numpy(train_chunks[~is_val]).unsqueeze(1)
val_x = torch.from_numpy(train_chunks[is_val]).unsqueeze(1)

valid_chunks = np.load(spec_dir / 'valid_chunks.npy')
valid_seq_ids = np.load(spec_dir / 'valid_seq_ids.npy')
valid_chunks = (valid_chunks - mean) / std

labels = pd.read_csv(FEATURES_DIR / 'validation_features.csv')
y = labels['anomaly'].to_numpy()
rule_flag = ((labels['is_constant'] == 1) | (labels['is_stuck'] == 1)).to_numpy()
n_recordings = len(labels)

# same tune / test split and folds as SVM and IF
all_idx = np.arange(n_recordings)
tune_idx, test_idx = train_test_split(all_idx, test_size=0.5, stratify=y, random_state=42)
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


# ------------------ training ------------------

def avg_loss(model, loader, loss_fn):
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for (batch,) in loader:
            batch = batch.to(device)
            total += loss_fn(model(batch), batch).item() * batch.shape[0]
            count += batch.shape[0]
    return total / count


def train_model(latent_size):
    """
    Train one autoencoder, log its losses to MLflow,
    return the version with the best val loss
    """
    torch.manual_seed(SEED)

    model = Autoencoder(latent_size).to(device)
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    fit_loader = DataLoader(TensorDataset(fit_x), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(val_x), batch_size=BATCH_SIZE, shuffle=False)

    best_val_loss = float('inf')
    best_state = None
    fit_losses = []
    val_losses = []

    for epoch in range(1, EPOCHS + 1):
        start_time = time.time()
        model.train()

        for (batch,) in fit_loader:
            batch = batch.to(device)
            loss = loss_fn(model(batch), batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        fit_loss = avg_loss(model, fit_loader, loss_fn)
        val_loss = avg_loss(model, val_loader, loss_fn)
        fit_losses.append(fit_loss)
        val_losses.append(val_loss)

        mlflow.log_metric('fit_loss', fit_loss, step=epoch)
        mlflow.log_metric('val_loss', val_loss, step=epoch)
        print(f"  epoch {epoch:2d}  fit {fit_loss:.4f}  val {val_loss:.4f}  ({time.time() - start_time:.0f}s)")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {}
            for key, value in model.state_dict().items():
                best_state[key] = value.clone()

    model.load_state_dict(best_state)
    mlflow.log_metric('best_val_loss', best_val_loss)
    return model, fit_losses, val_losses


# ------------------ scoring ------------------

def chunk_errors(model):
    """
    Reconstruction error of every validation chunk, grouped by recording, (594, 14)
    """
    model.eval()
    errors = []
    with torch.no_grad():
        for start in range(0, len(valid_chunks), 512):
            batch = torch.from_numpy(valid_chunks[start:start + 512]).unsqueeze(1).to(device)
            batch_errors = ((model(batch) - batch) ** 2).mean(dim=(1, 2, 3))
            for e in batch_errors.cpu().numpy():
                errors.append(e)
    errors = np.array(errors)

    by_recording = []
    for seq_id in range(n_recordings):
        by_recording.append(errors[valid_seq_ids == seq_id])
    return np.array(by_recording)


def recording_scores(errors_by_recording, method):
    """
    Turn each recording's 14 chunk errors into one score
    """
    scores = []
    for row in errors_by_recording:
        if method == 'max':
            scores.append(np.max(row))
        else:   # 'top3', avg of the 3 worst chunks
            worst_three = np.sort(row)[-3:]
            scores.append(np.mean(worst_three))
    return np.array(scores)


def pick_threshold(s, labels_part):
    best_t = None
    best_f1 = -1
    for t in np.unique(s):
        f1 = f1_score(labels_part, (s >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t = t
    return best_t


def cross_validate(scores, use_rule):
    """
    5 folds on the tune half, threshold picked on 4 folds, measured on the 5th.
    Returns mean and std of each metric.
    """
    s = scores.copy()
    if use_rule:
        s[rule_flag] = s.max() + 1

    names = ['precision', 'recall', 'accuracy', 'f1', 'roc_auc', 'pr_auc']
    per_fold = {}
    for name in names:
        per_fold[name] = []

    for fit_pos, eval_pos in folds.split(tune_idx, y[tune_idx]):
        idx_fit = tune_idx[fit_pos]
        idx_eval = tune_idx[eval_pos]

        t = pick_threshold(s[idx_fit], y[idx_fit])
        pred = (s[idx_eval] >= t).astype(int)
        true = y[idx_eval]

        per_fold['precision'].append(precision_score(true, pred, zero_division=0))
        per_fold['recall'].append(recall_score(true, pred, zero_division=0))
        per_fold['accuracy'].append(accuracy_score(true, pred))
        per_fold['f1'].append(f1_score(true, pred, zero_division=0))
        per_fold['roc_auc'].append(roc_auc_score(true, s[idx_eval]))
        per_fold['pr_auc'].append(average_precision_score(true, s[idx_eval]))


    summary = {}
    for name in names:
        summary[name + '_mean'] = float(np.mean(per_fold[name]))
        summary[name + '_std'] = float(np.std(per_fold[name]))
    return summary


def save_learning_curve(fit_losses, val_losses, path):
    epochs = range(1, len(fit_losses) + 1)
    plt.figure(figsize=(7, 4))
    plt.plot(epochs, fit_losses, label='fit (training chunks)')
    plt.plot(epochs, val_losses, label='val (held-out healthy recordings)')
    plt.xlabel('epoch')
    plt.ylabel('reconstruction error (MSE)')
    plt.title('Autoencoder learning curve')
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


# ------------------ the grid ------------------

summary_rows = []

for latent_size in LATENT_SIZES:
    print(f"\n=== latent size {latent_size} ===")

    with mlflow.start_run(run_name=f"latent_{latent_size}"):
        mlflow.log_params({
            'latent_size': latent_size,
            'epochs': EPOCHS,
            'learning_rate': LEARNING_RATE,
            'batch_size': BATCH_SIZE,
            'input': 'log spectrogram chunks 128x32 (~4 s)'
        })

        model, fit_losses, val_losses = train_model(latent_size)

        model_path = model_dir / f'autoencoder_latent{latent_size}.pt'
        torch.save(model.state_dict(), model_path)
        curve_path = model_dir / f'learning_curve_latent{latent_size}.png'
        save_learning_curve(fit_losses, val_losses, curve_path)
        mlflow.log_artifact(str(model_path))
        mlflow.log_artifact(str(curve_path))

        errors_by_recording = chunk_errors(model)

        for method in SCORING_METHODS:
            scores = recording_scores(errors_by_recording, method)

            for use_rule in [False, True]:
                summary = cross_validate(scores, use_rule)
                prefix = f"{method}_{'rule' if use_rule else 'norule'}_"
                for name, value in summary.items():
                    mlflow.log_metric(prefix + name, value)

                summary_rows.append({
                    'latent': latent_size,
                    'scoring': method,
                    'rule': use_rule,
                    'accuracy': f"{summary['accuracy_mean']:.3f} ± {summary['accuracy_std']:.3f}",
                    'roc_auc': f"{summary['roc_auc_mean']:.3f} ± {summary['roc_auc_std']:.3f}",
                    'pr_auc': f"{summary['pr_auc_mean']:.3f} ± {summary['pr_auc_std']:.3f}",
                    'f1': f"{summary['f1_mean']:.3f} ± {summary['f1_std']:.3f}"
                })

print("\n" + pd.DataFrame(summary_rows).to_string(index=False))
print("\nmlflow ui --backend-store-uri sqlite:///mlflow.db  (run from repo root)")