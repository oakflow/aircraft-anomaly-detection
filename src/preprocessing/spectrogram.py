import numpy as np
from scipy.signal import spectrogram
from pathlib import Path
from preprocessing.data_loader import load_hdf5, train, valid

root = Path(__file__).parents[2]
out_dir = root / "data" / "spectrograms"
out_dir.mkdir(parents=True, exist_ok=True)

hz = 1024
nperseg = 256
noverlap = 128
chunk_frames = 32

def recording_to_chunks(signal):
    """
    Converts one 60s recording into log-spectrogram chunks,
    each 128 frequency bins x 32 time steps (~4s)
    """
    centered_signal = signal - np.mean(signal)

    frequencies, times, Sxx = spectrogram(
        centered_signal,
        fs=hz,
        nperseg=nperseg,
        noverlap=noverlap
    )

    log_Sxx = np.log10(Sxx[:128, :] + 1e-12)  # take only the first 128 frequency bins

    chunks = []
    n_chunks = log_Sxx.shape[1] // chunk_frames # 479 // 32 = 14 chunks per recording

    for i in range(n_chunks):
        start = i * chunk_frames
        end = start + chunk_frames
        chunk = log_Sxx[:, start:end]
        chunks.append(chunk)

    return chunks

def build_chunks(X):
    """
    Build chunks for every recording,
    and remember which recording (seqID) each chunk came from
    """

    all_chunks = []
    seq_ids = []

    for seq_id in range(len(X)):
        chunks = recording_to_chunks(X[seq_id])

        for chunk in chunks:
            all_chunks.append(chunk)
            seq_ids.append(seq_id)

    return np.array(all_chunks, dtype=np.float32), np.array(seq_ids)

X_train = load_hdf5(train)
X_valid = load_hdf5(valid)

train_chunks, train_seq_ids = build_chunks(X_train)
valid_chunks, valid_seq_ids = build_chunks(X_valid)

# normalization stats from training set only
mean = np.mean(train_chunks)
std = np.std(train_chunks)

# preview
# print(f"train chunks: {train_chunks.shape}, valid chunks: {valid_chunks.shape}")
# print("mean:", mean, "std:", std)

# save to disk
# np.save(out_dir / 'train_chunks.npy', train_chunks)
# np.save(out_dir / 'train_seq_ids.npy', train_seq_ids)
# np.save(out_dir / 'valid_chunks.npy', valid_chunks)
# np.save(out_dir / 'valid_seq_ids.npy', valid_seq_ids)
# np.save(out_dir / 'norm_stats.npy', np.array([mean, std]))