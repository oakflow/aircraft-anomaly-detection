import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import TensorDataset, DataLoader
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (precision_score, recall_score, f1_score, accuracy_score,
                             roc_auc_score, average_precision_score,
                             confusion_matrix, ConfusionMatrixDisplay)

sys.path.append(str(Path(__file__).resolve().parents[2] / 'preprocessing'))
from data_loader import load_hdf5, train, valid

# ------------------ settings ------------------

WINDOW = 1024 # 1-second windows, 60 per recording
REP_DIM = 32 # size of the learned representation
EPOCHS = 20
CHECKPOINTS = [5, 10, 15, 20] # epochs compared in cross-validation
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-6
BATCH_SIZE = 256
VAL_FRAC = 0.1
SEED = 42
RUN_TEST = False # keep False while choosing

root = Path(__file__).resolve().parents[3]
features_dir = root / 'data' / 'processed' / 'v1'
model_path = root / 'models' / 'shared' / 'deep_svdd.pt'
results_dir = root / 'results' / 'deep_svdd'
results_dir.mkdir(parents=True, exist_ok=True)

torch.manual_seed(SEED)
np.random.seed(SEED)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print("device:", device)


# ------------------ the 1D Deep SVDD network ------------------

class RawSVDD(nn.Module):
    """
    1D CNN on raw 1-second windows -> REP_DIM numbers.
    No bias terms and batch norm without learnable shift (affine=False),
    so the network cannot cheat by mapping everything onto the centre.
    Each stride-2 conv halves the length: 1024 -> 512 -> 256 -> 128 -> 64
    """

    def __init__(self, rep_dim):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(16, affine=False),
            nn.LeakyReLU(),
            nn.Conv1d(16, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(32, affine=False),
            nn.LeakyReLU(),
            nn.Conv1d(32, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(64, affine=False),
            nn.LeakyReLU(),
            nn.Conv1d(64, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(64, affine=False),
            nn.LeakyReLU()
        )
        self.fc = nn.Linear(64 * 64, rep_dim, bias=False)

    def forward(self, x):
        x = self.conv(x)
        x = x.flatten(start_dim=1)
        return self.fc(x)


# ------------------ data ------------------

def to_windows(X):
    """
    Raw signal cut into 1s windows
    (recordings, 61440) -> (recordings * 60, 1, 1024), plus which recording each window came from
    """
    n_windows = X.shape[1] // WINDOW
    windows = []
    seq_ids = []
    for seq_id in range(len(X)):
        for w in range(n_windows):
            windows.append(X[seq_id, w * WINDOW:(w + 1) * WINDOW])
            seq_ids.append(seq_id)
    windows = np.array(windows, dtype=np.float32)[:, None, :]
    return windows, np.array(seq_ids)


X_train = load_hdf5(train).astype(np.float32)
X_valid = load_hdf5(valid).astype(np.float32)

# one global mean and std from training only
mean = X_train.mean()
std = X_train.std()
X_train = (X_train - mean) / std
X_valid = (X_valid - mean) / std

train_windows, train_seq_ids = to_windows(X_train)
valid_windows, valid_seq_ids = to_windows(X_valid)
del X_train, X_valid
print("train windows:", train_windows.shape, " valid windows:", valid_windows.shape)

# hold out whole healthy recordings to watch distances on unseen healthy data
rng = np.random.default_rng(SEED)
recording_ids = np.unique(train_seq_ids)
shuffled = rng.permutation(recording_ids)
val_recordings = shuffled[:int(len(recording_ids) * VAL_FRAC)]
is_val = np.isin(train_seq_ids, val_recordings)

fit_x = torch.from_numpy(train_windows[~is_val])
val_x = torch.from_numpy(train_windows[is_val])
valid_x = torch.from_numpy(valid_windows)

labels = pd.read_csv(features_dir / 'validation_features.csv')
y = labels['anomaly'].to_numpy()
rule_flag = ((labels['is_constant'] == 1) | (labels['is_stuck'] == 1)).to_numpy()
n_recordings = len(labels)

all_idx = np.arange(n_recordings)
tune_idx, test_idx = train_test_split(all_idx, test_size=0.5, stratify=y, random_state=42)
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


# ------------------ helpers ------------------

def embed(model, x_tensor):
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(x_tensor), 2048):
            out.append(model(x_tensor[start:start + 2048].to(device)).cpu())
    return torch.cat(out)


def mean_distance(model, x_tensor, c):
    z = embed(model, x_tensor)
    return float(((z - c.cpu()) ** 2).sum(dim=1).mean())


def recording_scores(model, c):
    """
    Distance of every validation window to the centre,
    then each recording's score = mean of its 3 most distant windows
    """
    z = embed(model, valid_x)
    window_dist = ((z - c.cpu()) ** 2).sum(dim=1).numpy()

    by_recording = []
    scores = []
    for seq_id in range(n_recordings):
        row = window_dist[valid_seq_ids == seq_id]
        by_recording.append(row)
        scores.append(np.mean(np.sort(row)[-3:]))
    return np.array(scores), np.array(by_recording)


def with_rule(s):
    s = s.copy()
    s[rule_flag] = s.max() + 1
    return s


def pick_threshold(s, labels_part):
    best_t = None
    best_f1 = -1
    for t in np.unique(s):
        f1 = f1_score(labels_part, (s >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t = t
    return best_t


def metrics(true, pred, s):
    return {
        'accuracy': accuracy_score(true, pred),
        'precision': precision_score(true, pred, zero_division=0),
        'recall': recall_score(true, pred, zero_division=0),
        'f1': f1_score(true, pred, zero_division=0),
        'roc_auc': roc_auc_score(true, s),
        'pr_auc': average_precision_score(true, s)
    }


def cross_validate(scores, use_rule):
    s = with_rule(scores) if use_rule else scores
    names = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'pr_auc']
    per_fold = {}
    for name in names:
        per_fold[name] = []

    for fit_pos, eval_pos in folds.split(tune_idx, y[tune_idx]):
        idx_fit = tune_idx[fit_pos]
        idx_eval = tune_idx[eval_pos]
        t = pick_threshold(s[idx_fit], y[idx_fit])
        result = metrics(y[idx_eval], (s[idx_eval] >= t).astype(int), s[idx_eval])
        for name in names:
            per_fold[name].append(result[name])

    summary = {}
    for name in names:
        summary[name] = (float(np.mean(per_fold[name])), float(np.std(per_fold[name])))
    return summary


# ------------------ training ------------------

model = RawSVDD(REP_DIM).to(device)

# centre c = avg representation of the healthy training windows (before training), kept fixed
c = embed(model, fit_x).mean(dim=0)
eps = 0.1
for i in range(len(c)):
    if abs(c[i]) < eps:
        c[i] = eps if c[i] >= 0 else -eps
c = c.to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
fit_loader = DataLoader(TensorDataset(fit_x), batch_size=BATCH_SIZE, shuffle=True)

fit_losses = []
val_losses = []
saved_states = {}

for epoch in range(1, EPOCHS + 1):
    start_time = time.time()
    model.train()

    for (batch,) in fit_loader:
        batch = batch.to(device)
        loss = ((model(batch) - c) ** 2).sum(dim=1).mean()  # pull healthy windows towards c
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    fit_loss = mean_distance(model, fit_x, c)
    val_loss = mean_distance(model, val_x, c)
    fit_losses.append(fit_loss)
    val_losses.append(val_loss)
    print(f"epoch {epoch:2d}  fit dist {fit_loss:.5f}  val dist {val_loss:.5f}  ({time.time() - start_time:.0f}s)")

    if epoch in CHECKPOINTS:
        state = {}
        for key, value in model.state_dict().items():
            state[key] = value.clone()
        saved_states[epoch] = state

if val_losses[-1] < 1e-4:
    print("WARNING: distances are ~0, the model has likely collapsed")

plt.figure(figsize=(7, 4))
plt.plot(range(1, EPOCHS + 1), fit_losses, label='fit (training windows)')
plt.plot(range(1, EPOCHS + 1), val_losses, label='val (held-out healthy recordings)')
plt.xlabel('epoch')
plt.ylabel('mean squared distance to centre')
plt.title('Deep SVDD (raw 1D) learning curve')
plt.legend()
plt.tight_layout()
plt.savefig(results_dir / 'deep_svdd_learning_curve.png', dpi=200)
plt.close()


# ------------------ choose the checkpoint by CV on the tune half ------------------

best_epoch = None
best_auc = -1
best_scores = None
best_by_recording = None

for epoch in CHECKPOINTS:
    model.load_state_dict(saved_states[epoch])
    scores, by_recording = recording_scores(model, c)

    for use_rule in [False, True]:
        summary = cross_validate(scores, use_rule)
        line = f"epoch {epoch:2d} CV {'with rule' if use_rule else 'no rule  '}:"
        for name, (m, s) in summary.items():
            line += f"  {name} {m:.3f}±{s:.3f}"
        print(line)

        if use_rule and summary['roc_auc'][0] > best_auc:
            best_auc = summary['roc_auc'][0]
            best_epoch = epoch
            best_scores = scores
            best_by_recording = by_recording

print(f"\nchosen checkpoint: epoch {best_epoch} (CV ROC-AUC with rule {best_auc:.3f})")
model.load_state_dict(saved_states[best_epoch])
torch.save({'model': model.state_dict(), 'center': c.cpu(), 'epoch': best_epoch,
            'mean': float(mean), 'std': float(std)}, model_path)


# ------------------ final test (once) and shared results files ------------------

split = np.array(['tune'] * n_recordings, dtype=object)
split[test_idx] = 'test'

for use_rule, suffix in [(False, 'no_rule'), (True, 'rule')]:
    s = with_rule(best_scores) if use_rule else best_scores
    t = pick_threshold(s[tune_idx], y[tune_idx])
    predictions = (s >= t).astype(int)

    if RUN_TEST:
        result = metrics(y[test_idx], predictions[test_idx], s[test_idx])
        line = f"TEST {'with rule' if use_rule else 'no rule  '}:"
        for name, value in result.items():
            line += f"  {name} {value:.3f}"
        print(line)

        cm = confusion_matrix(y[test_idx], predictions[test_idx], labels=[0, 1])
        print(cm)
        ConfusionMatrixDisplay(cm, display_labels=['Normal', 'Anomaly']).plot(cmap='Blues')
        plt.title(('Deep SVDD raw with the rule' if use_rule else 'Deep SVDD raw without the rule') + ' (test half)')
        plt.savefig(results_dir / f'deep_svdd_raw_confusion_matrix_{suffix}.png', dpi=300, bbox_inches='tight')
        plt.close()

    pd.DataFrame({
        'seq_id': labels['seq_id'],
        'anomaly': y,
        'score': best_scores,   # mean of the 3 most distant 1s windows, higher = more anomalous
        'prediction': predictions,
        'split': split
    }).to_csv(results_dir / f'deep_svdd_raw_results_{suffix}.csv', index=False)

np.save(results_dir / 'deep_svdd_raw_window_distances.npy', best_by_recording)
print("saved results/deep_svdd/ and models/shared/deep_svdd.pt")