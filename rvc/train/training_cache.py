"""Shared training metadata and optional local shards for TorchTPU.

Run python -m rvc.train.training_cache logs/MODEL to pack a finished experiment.
The original audio and NumPy files remain authoritative.
"""

import argparse
import hashlib
import io
import json
import os
import struct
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
_OPEN_RDONLY = os.O_RDONLY | getattr(os, "O_BINARY", 0)
_HEADER_PROBE_BYTES = 128
# Offsets into filelist.txt, audio metadata, and optional packed record location.
ROW = np.dtype([
    ("start", "<i8"), ("end", "<i8"), ("speaker", "<i8"), ("frames", "<i8"),
    ("path_len", "<i4"),
    ("mtime", "<i8", 4), ("size", "<i8", 4), ("shard", "<i4"), ("offset", "<i8"),
])


def _parse_audio_frames(head, file_size, hop, sample_rate, path):
    """Fast header parser for standard mono WAV (PCM_16/FLOAT) and FLAC."""
    end = len(head)
    if end >= 44 and head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        pos = 12
        fmt_ok = False
        block_align = 0
        while pos + 8 <= end:
            cid = head[pos:pos + 4]
            csize = struct.unpack_from("<I", head, pos + 4)[0]
            pos += 8
            if cid == b"fmt " and csize >= 16 and pos + 16 <= end:
                audio_fmt, channels, sr, _, block_align, bits = struct.unpack_from(
                    "<HHIIHH", head, pos
                )
                if (audio_fmt == 1 and bits == 16 and block_align == 2) or (
                    audio_fmt == 3 and bits == 32 and block_align == 4
                ):
                    if sr != sample_rate or channels != 1:
                        raise ValueError(f"Expected mono audio at {sample_rate} Hz in {path}")
                    fmt_ok = True
                else:
                    return None
            elif cid == b"data" and fmt_ok:
                if csize != 0xFFFFFFFF and pos + csize <= file_size:
                    return (csize // block_align) // hop
                return None
            pos += csize + (csize & 1)
        return None
    if end >= 26 and head[:4] == b"fLaC" and (head[4] & 0x7F) == 0 and head[5:8] == b"\x00\x00\x22":
        packed = struct.unpack_from(">Q", head, 18)[0]
        sr = (packed >> 44) & 0xFFFFF
        channels = ((packed >> 41) & 0x7) + 1
        total_samples = packed & 0xFFFFFFFFF
        if sr != sample_rate or channels != 1:
            raise ValueError(f"Expected mono audio at {sample_rate} Hz in {path}")
        if total_samples > 0:
            return total_samples // hop
    return None


def _sf_audio_frames(path, hop, sample_rate, file_size=None):
    info = sf.info(path)
    if info.samplerate != sample_rate or info.channels != 1:
        raise ValueError(f"Expected mono audio at {sample_rate} Hz in {path}")
    if info.format == "FLAC" or info.subtype in {"FLOAT", "PCM_16"}:
        return info.frames // hop
    size = os.path.getsize(path) if file_size is None else file_size
    return size // (3 * hop)


def audio_frames_and_stat(path, hop, sample_rate):
    """Return (frames, mtime_ns, size) using a single open+fstat for standard WAV/FLAC."""
    fd = os.open(path, _OPEN_RDONLY)
    try:
        st = os.fstat(fd)
        head = os.read(fd, _HEADER_PROBE_BYTES)
    finally:
        os.close(fd)
    frames = _parse_audio_frames(head, st.st_size, hop, sample_rate, path)
    if frames is None:
        frames = _sf_audio_frames(path, hop, sample_rate, file_size=st.st_size)
    return frames, st.st_mtime_ns, st.st_size


def audio_frames(path, hop, sample_rate):
    return audio_frames_and_stat(path, hop, sample_rate)[0]


def _manifest_key(path, hop, rate):
    digest = hashlib.sha256(f"v1:{hop}:{rate}:".encode())
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _line_count(path):
    with path.open("rb") as f:
        return sum(1 for _ in f)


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


def _shards_match(table, path):
    count = len(table)
    if not count:
        return True
    # Only the last record in each shard determines its total size.
    ends = np.r_[np.flatnonzero(np.diff(table["shard"])), count - 1]
    shards_dir = path.parent / ".training-shards"
    for row in table[ends]:
        shard = shards_dir / f"{row['shard']}.bin"
        if not shard.is_file() or shard.stat().st_size != row["offset"] + row["size"].sum():
            return False
    return True


def _matches(table, path, packed):
    """Check source replacements, including in-place rewrites of a slice."""
    expected = len(table)
    n = 4 if packed else 1
    label = "Validating training shards" if packed else "Validating dataset cache"
    seen = {}
    if n == 1:
        mtimes0 = table["mtime"][:, 0].tolist()
        sizes0 = table["size"][:, 0].tolist()
        with path.open("r", encoding="utf-8") as f:
            rows = DatasetProgress(f, label, total=expected)
            count = 0
            for i, line in enumerate(rows):
                if i >= expected:
                    return False
                audio_path = line.partition("|")[0].strip()
                cached = seen.get(audio_path)
                if cached is None:
                    try:
                        st = os.stat(audio_path)
                    except OSError:
                        return False
                    cached = (st.st_mtime_ns, st.st_size)
                    seen[audio_path] = cached
                if cached[0] != mtimes0[i] or cached[1] != sizes0[i]:
                    return False
                count += 1
        return count == expected

    mtimes = table["mtime"].tolist()
    sizes = table["size"].tolist()
    with path.open("r", encoding="utf-8") as f:
        rows = DatasetProgress(f, label, total=expected)
        count = 0
        for i, line in enumerate(rows):
            if i >= expected:
                return False
            parts = line.strip().split("|")
            if len(parts) != 5:
                return False
            row_mtimes = mtimes[i]
            row_sizes = sizes[i]
            for j in range(4):
                src = parts[j]
                cached = seen.get(src)
                if cached is None:
                    try:
                        st = os.stat(src)
                    except OSError:
                        return False
                    cached = (st.st_mtime_ns, st.st_size)
                    seen[src] = cached
                if cached[0] != row_mtimes[j] or cached[1] != row_sizes[j]:
                    return False
            count += 1
    if count != expected:
        return False
    return _shards_match(table, path)


def _read_file_and_stat(path):
    fd = os.open(path, _OPEN_RDONLY)
    try:
        st = os.fstat(fd)
        chunks = []
        while True:
            chunk = os.read(fd, 1024**2)
            if not chunk:
                break
            chunks.append(chunk)
    finally:
        os.close(fd)
    data = chunks[0] if len(chunks) == 1 else b"".join(chunks)
    if len(data) != st.st_size:
        raise RuntimeError("Inputs changed during packing. Stop extraction before packing.")
    return data, st.st_mtime_ns, st.st_size


def _build(path, target, hop, rate, pack=False):
    count = _line_count(path)
    table = np.zeros(count, dtype=ROW)
    starts = table["start"]
    ends = table["end"]
    speakers = table["speaker"]
    path_lens = table["path_len"]
    frames_col = table["frames"]
    mtimes_col = table["mtime"]
    sizes_col = table["size"]
    shards_col = table["shard"]
    offsets_col = table["offset"]
    shard = None
    shard_id = -1
    seen_audio = {}
    label = "Packing training shards" if pack else "Building dataset cache"
    with DatasetProgress(_rows(path), label, total=count) as rows, ExitStack() as stack:
        for i, (start, end, paths, speaker) in enumerate(rows):
            starts[i] = start
            ends[i] = end
            speakers[i] = speaker
            path_lens[i] = len(paths[1])
            if not pack:
                audio_path = paths[0]
                cached = seen_audio.get(audio_path)
                if cached is None:
                    cached = audio_frames_and_stat(audio_path, hop, rate)
                    seen_audio[audio_path] = cached
                frames_col[i] = cached[0]
                mtimes_col[i, 0] = cached[1]
                sizes_col[i, 0] = cached[2]
                continue

            blobs = []
            mtimes = []
            sizes = []
            for source in paths:
                raw, mtime_ns, size = _read_file_and_stat(source)
                blobs.append(raw)
                mtimes.append(mtime_ns)
                sizes.append(size)
            audio_raw = blobs[0]
            frames = _parse_audio_frames(
                audio_raw[:_HEADER_PROBE_BYTES], sizes[0], hop, rate, paths[0]
            )
            if frames is None:
                frames = _sf_audio_frames(paths[0], hop, rate, file_size=sizes[0])
            frames_col[i] = frames
            mtimes_col[i] = mtimes
            sizes_col[i] = sizes
            total_size = sum(sizes)
            if shard is None or shard.tell() + total_size > SHARD_BYTES:
                stack.close()
                shard_id += 1
                shard = stack.enter_context((target.parent / f"{shard_id}.bin").open("wb"))
            shards_col[i] = shard_id
            offsets_col[i] = shard.tell()
            for raw in blobs:
                shard.write(raw)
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

    def __init__(self, data, prepare=True, validate=True):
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
                if table.dtype == ROW:
                    valid = (
                        _matches(table, self.path, self.packed)
                        if validate
                        else (
                            len(table) == _line_count(self.path)
                            and (not self.packed or _shards_match(table, self.path))
                        )
                    )
                    if valid:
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
