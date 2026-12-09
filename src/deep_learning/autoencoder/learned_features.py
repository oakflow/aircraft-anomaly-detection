import numpy as np
import pandas as pd
import torch
from pathlib import Path
from ae import Autoencoder

# ------------------ settings ------------------

LATENT_SIZE = 128   # the tuned autoencoder
BATCH_SIZE = 512

root = Path(__file__).resolve().parents[3]
spec_dir = root / 'data' / 'spectrograms'
model_path = root / 'models' / 'shared' / 'autoencoder_latent128.pt'
v1_dir = root / 'data' / 'processed' / 'v1'       # for the rule flags and labels
out_dir = root / 'data' / 'processed' / 'learned' # same layout as v1/ and v2/
out_dir.mkdir(parents=True, exist_ok=True)

device = 'cuda' if torch.cuda.is_available() else 'cpu'


# ------------------ load the trained autoencoder ------------------

model = Autoencoder(LATENT_SIZE).to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

mean, std = np.load(spec_dir / 'norm_stats.npy')


def encode_chunks(chunks):
    """
    Run every chunk through the ENCODER only -> 128 learned numbers per chunk
    """
    chunks = (chunks - mean) / std  # same normalization as training
    latents = []
    with torch.no_grad():
        for start in range(0, len(chunks), BATCH_SIZE):
            batch = torch.from_numpy(chunks[start:start + BATCH_SIZE]).unsqueeze(1).to(device)
            z = model.encode(batch)
            for row in z.cpu().numpy():
                latents.append(row)
    return np.array(latents)


def average_per_recording(latents, seq_ids):
    """
    Average a recording's 14 chunk vectors into one 128-number row
    """
    n_recordings = int(seq_ids.max()) + 1
    rows = []
    for seq_id in range(n_recordings):
        rows.append(latents[seq_ids == seq_id].mean(axis=0))
    return np.array(rows)


def to_feature_table(rows):
    """
    One column per learned feature: latent_0 ... latent_127
    """
    columns = []
    for i in range(rows.shape[1]):
        columns.append(f'latent_{i}')
    return pd.DataFrame(rows, columns=columns)


# ------------------ training recordings ------------------

train_chunks = np.load(spec_dir / 'train_chunks.npy')
train_seq_ids = np.load(spec_dir / 'train_seq_ids.npy')
train_rows = average_per_recording(encode_chunks(train_chunks), train_seq_ids)

train_v1 = pd.read_csv(v1_dir / 'training_features.csv')
training_features = to_feature_table(train_rows)
training_features.insert(0, 'seq_id', train_v1['seq_id'])
# keep the rule flags so the classical scripts' rule layer works unchanged
training_features['is_constant'] = train_v1['is_constant']
training_features['is_stuck'] = train_v1['is_stuck']


# ------------------ validation recordings ------------------

valid_chunks = np.load(spec_dir / 'valid_chunks.npy')
valid_seq_ids = np.load(spec_dir / 'valid_seq_ids.npy')
valid_rows = average_per_recording(encode_chunks(valid_chunks), valid_seq_ids)

valid_v1 = pd.read_csv(v1_dir / 'validation_features.csv')
validation_features = to_feature_table(valid_rows)
validation_features.insert(0, 'seq_id', valid_v1['seq_id'])
validation_features['is_constant'] = valid_v1['is_constant']
validation_features['is_stuck'] = valid_v1['is_stuck']
validation_features['anomaly'] = valid_v1['anomaly']


# ------------------ save, same format as v1 / v2 ------------------

training_features.to_csv(out_dir / 'training_features.csv', index=False)
validation_features.to_csv(out_dir / 'validation_features.csv', index=False)

print("train:", training_features.shape, " valid:", validation_features.shape)
print("saved data/processed/learned/training_features.csv and validation_features.csv")