"""Shared training metadata and optional local shards for TorchTPU.

Run python -m rvc.train.training_cache logs/MODEL to pack a finished experiment.
The original audio and NumPy files remain authoritative.
"""

import argparse
import hashlib
import io
import json
import os
import tempfile
from collections import OrderedDict
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import soundfile as sf

if __package__:
    from .dataset_progress import DatasetProgress
else:
    from dataset_progress import DatasetProgress

SHARD_BYTES = 512 * 1024**2
# Offsets into filelist.txt, audio metadata, and optional packed record location.
ROW = np.dtype([
    ("start", "<i8"), ("end", "<i8"), ("speaker", "<i8"), ("frames", "<i8"),
    ("path_len", "<i4"),
    ("mtime", "<i8", 4), ("size", "<i8", 4), ("shard", "<i4"), ("offset", "<i8"),
])


def audio_frames(path, hop, sample_rate):
    info = sf.info(path)
    if info.samplerate != sample_rate or info.channels != 1:
        raise ValueError(f"Expected mono audio at {sample_rate} Hz in {path}")
    if info.format == "FLAC" or info.subtype in {"FLOAT", "PCM_16"}:
        return info.frames // hop
    return os.path.getsize(path) // (3 * hop)


def _manifest_key(path, hop, rate):
    digest = hashlib.sha256(f"v1:{hop}:{rate}:".encode())
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rows(path):
    with path.open("rb") as f:
        start = 0
        for line in f:
            end = start + len(line)
            *paths, speaker = line.decode("utf-8").strip().split("|")
            if len(paths) != 4 or not speaker.isdecimal():
                raise ValueError(f"Invalid file list entry at byte {start} in {path}")
            yield start, end, paths, int(speaker)
            start = end


def _stats(paths):
    stats = [os.stat(p) for p in paths]
    return [s.st_mtime_ns for s in stats], [s.st_size for s in stats]


def _matches(table, path, packed):
    """Check source replacements, including in-place rewrites of a slice."""
    count = 0
    mtimes = table["mtime"]
    sizes = table["size"]
    n = 4 if packed else 1
    label = "Validating training shards" if packed else "Validating dataset cache"
    rows = DatasetProgress(_rows(path), label, total=len(table))
    for i, (_, _, paths, _) in enumerate(rows):
        if i >= len(table):
            return False
        for j in range(n):
            stat = os.stat(paths[j])
            if stat.st_mtime_ns != mtimes[i, j] or stat.st_size != sizes[i, j]:
                return False
        count += 1
    if count != len(table):
        return False
    if packed and count:
        # Only the last record in each shard determines its total size.
        ends = np.r_[np.flatnonzero(np.diff(table["shard"])), count - 1]
        for row in table[ends]:
            shard = path.parent / ".training-shards" / f"{row['shard']}.bin"
            if not shard.is_file() or shard.stat().st_size != row["offset"] + row["size"].sum():
                return False
    return True


def _build(path, target, hop, rate, pack=False):
    with path.open("rb") as f:
        count = sum(1 for _ in f)
    table = np.zeros(count, dtype=ROW)
    shard = None
    shard_id = -1
    label = "Packing training shards" if pack else "Building dataset cache"
    with DatasetProgress(_rows(path), label, total=count) as rows, ExitStack() as stack:
        for i, (start, end, paths, speaker) in enumerate(rows):
            row = table[i]
            row["start"], row["end"], row["speaker"] = start, end, speaker
            row["path_len"] = len(paths[1])
            row["frames"] = audio_frames(paths[0], hop, rate)
            mtimes, sizes = _stats(paths if pack else paths[:1])
            row["mtime"][:len(mtimes)] = mtimes
            row["size"][:len(sizes)] = sizes
            if pack:
                if shard is None or shard.tell() + sum(sizes) > SHARD_BYTES:
                    stack.close()
                    shard_id += 1
                    shard = stack.enter_context((target.parent / f"{shard_id}.bin").open("wb"))
                row["shard"], row["offset"] = shard_id, shard.tell()
                for source in paths:
                    with open(source, "rb") as f:
                        while chunk := f.read(1024**2):
                            shard.write(chunk)
                if shard.tell() - row["offset"] != sum(sizes):
                    raise RuntimeError("Inputs changed during packing. Stop extraction before packing.")
    # A reader should never see a partially written index.
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            np.save(f, table, allow_pickle=False)
            f.close()
            os.replace(temp, target)
        finally:
            temp.unlink(missing_ok=True)


def pack_experiment(root):
    root = Path(root)
    data = json.loads((root / "config.json").read_text())["data"]
    path = root / "filelist.txt"
    hop, rate = data["hop_length"], data["sample_rate"]
    key = _manifest_key(path, hop, rate)
    destination = root / ".training-shards"
    if destination.exists():
        raise FileExistsError(f"Move or remove old packed data before rebuilding {destination}")
    with tempfile.TemporaryDirectory(dir=root, prefix=".packing-") as staging:
        target = Path(staging) / f"{key}.npy"
        _build(path, target, hop, rate, pack=True)
        if key != _manifest_key(path, hop, rate):
            raise RuntimeError("File list changed while packing.")
        os.rename(staging, destination)
    print(f"Packed training data in {destination}")


class TrainingCache:
    """Only filenames and filter settings cross the spawn boundary."""

    def __init__(self, data, prepare=True):
        self.path = Path(data.training_files)
        self.min_len = getattr(data, "min_text_len", 1)
        self.max_len = getattr(data, "max_text_len", 5000)
        hop, rate = data.hop_length, data.sample_rate
        key = _manifest_key(self.path, hop, rate)
        packed = self.path.parent / ".training-shards" / f"{key}.npy"
        self.packed = packed.is_file()
        self.index = packed if self.packed else self.path.parent / ".training-cache" / f"{key}.npy"
        if prepare:
            self.index.parent.mkdir(exist_ok=True)
            if self.index.exists():
                table = np.load(self.index, mmap_mode="r", allow_pickle=False)
                if table.dtype == ROW and _matches(table, self.path, self.packed):
                    self._open()
                    return
                if self.packed:
                    raise RuntimeError("Packed inputs changed. Move or rebuild .training-shards.")
            _build(self.path, self.index, hop, rate)
        self._open()

    def _open(self):
        self.table = np.asarray(np.load(self.index, mmap_mode="r", allow_pickle=False))
        self.lines = None
        self.shards = OrderedDict()
        lengths = self.table["path_len"]
        mask = (lengths >= self.min_len) & (lengths <= self.max_len)
        self.selected = None if mask.all() else np.flatnonzero(mask)

    def column(self, name):
        values = self.table[name]
        return values if self.selected is None else values[self.selected]

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if k not in {"table", "lines", "selected", "shards"}}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._open()

    def __del__(self):
        for handle in getattr(self, "shards", {}).values():
            handle.close()

    def __len__(self):
        return len(self.table) if self.selected is None else len(self.selected)

    def __getitem__(self, index):
        row = self.table[index if self.selected is None else self.selected[index]]
        if not self.packed:
            if self.lines is None:
                self.lines = np.asarray(np.memmap(self.path, dtype=np.uint8, mode="r"))
            return self.lines[row["start"]:row["end"]].tobytes().decode("utf-8").strip().split("|")
        key = int(row["shard"])
        shard = self.shards.pop(key, None)
        if shard is None:
            if len(self.shards) >= 192:
                self.shards.popitem(last=False)[1].close()
            shard = (self.index.parent / f"{key}.bin").open("rb", buffering=0)
        self.shards[key] = shard
        size = int(row["size"].sum())
        if hasattr(os, "pread"):
            raw = os.pread(shard.fileno(), size, int(row["offset"]))
        else:
            shard.seek(int(row["offset"]))
            raw = shard.read(size)
        if len(raw) != size:
            raise IOError(f"Truncated training shard {shard.name}")
        files = []
        start = 0
        for length in row["size"]:
            files.append(io.BytesIO(memoryview(raw)[start:start + length]))
            start += length
        return (*files, int(row["speaker"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pack training audio and labels into local shards.")
    parser.add_argument("experiment", type=Path)
    pack_experiment(parser.parse_args().experiment)
