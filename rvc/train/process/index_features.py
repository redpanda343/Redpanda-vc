"""Build FAISS training vectors with bounded memory on large experiments."""

import numpy as np
from sklearn.cluster import MiniBatchKMeans

MAX_RAW_FRAMES = 200_000
MAX_CENTERS = 10_000
BATCH_FRAMES = 32_768


def _features(path, channels):
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    if array.ndim != 2 or array.shape[1] != channels:
        raise RuntimeError(f"Feature file {path} has shape {array.shape}, expected [frames, {channels}].")
    return array


def _batches(paths, channels, capacity):
    buffer = np.empty((capacity, channels), dtype=np.float32)
    filled = 0
    for path in paths:
        array = _features(path, channels)
        offset = 0
        while offset < len(array):
            count = min(capacity - filled, len(array) - offset)
            buffer[filled : filled + count] = array[offset : offset + count]
            offset += count
            filled += count
            if filled == capacity:
                yield buffer
                filled = 0
    if filled:
        yield buffer[:filled]


def index_vectors(paths, channels, algorithm):
    # Read headers only until we know whether clustering is necessary.
    paths = list(paths)
    if not paths:
        raise RuntimeError("No training features found.")
    if channels is None:
        first = np.load(paths[0], mmap_mode="r", allow_pickle=False)
        if first.ndim != 2:
            raise RuntimeError(f"Expected a 2D feature matrix in {paths[0]}.")
        channels = first.shape[1]
    frames = 0
    for path in paths:
        frames += len(_features(path, channels))
        if frames > MAX_RAW_FRAMES:
            break
    if not frames:
        raise RuntimeError("Training features are empty.")

    rng = np.random.default_rng(1234)
    rng.shuffle(paths)
    if frames <= MAX_RAW_FRAMES:
        vectors = next(_batches(paths, channels, frames))
        rng.shuffle(vectors)
        if algorithm != "KMeans":
            return vectors
        return MiniBatchKMeans(
            n_clusters=min(MAX_CENTERS, frames), batch_size=BATCH_FRAMES,
            init="random", compute_labels=False, random_state=1234,
        ).fit(vectors).cluster_centers_

    # Shuffle files and frames so the first partial_fit sees multiple speakers.
    # The first batch must have at least as many samples as cluster centers.
    print("Clustering training features in bounded batches...", flush=True)
    model = MiniBatchKMeans(
        n_clusters=MAX_CENTERS, batch_size=BATCH_FRAMES,
        init="random", compute_labels=False, random_state=1234,
    )
    for batch in _batches(paths, channels, BATCH_FRAMES):
        rng.shuffle(batch)
        model.partial_fit(batch)
    return model.cluster_centers_
