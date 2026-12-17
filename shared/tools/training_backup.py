"""Keep frequent model backups separate from the large, static training data."""

import hashlib
import os
from pathlib import Path
import shutil
import tarfile
import tempfile

DATA_DIRS = {"sliced_audios", "sliced_audios_16k", "f0", "f0_voiced", "extracted"}
LOCAL_ONLY = {".training-cache", ".training-shards"}
ARCHIVES = ".dataset-archives"


def _archive_name(root):
    with (root / "filelist.txt").open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return f"{digest}.tar"


def _archive(root, archive):
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=archive.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        with tarfile.open(temp, "w|", bufsize=1024**2, dereference=True) as tar:
            for folder in sorted(DATA_DIRS):
                directory = root / folder
                if not directory.is_dir():
                    continue
                for file in directory.iterdir():
                    if file.is_file() and not file.is_symlink():
                        tar.add(file, arcname=f"{folder}/{file.name}", recursive=False)
                        tar.members.clear()
        os.replace(temp, archive)
    finally:
        temp.unlink(missing_ok=True)


def _restore(archive, destination):
    with tarfile.open(archive, "r|", bufsize=1024**2) as tar:
        for member in tar:
            parts = member.name.split("/")
            if (not member.isfile() or len(parts) != 2 or parts[0] not in DATA_DIRS
                    or parts[1] in {"", ".", ".."} or "\\" in member.name):
                raise ValueError(f"Invalid training archive entry {member.name}")
            tar.extract(member, destination, filter="data")
            tar.members.clear()


def sync_experiment(source, destination, action, include_dataset=True):
    source, destination = Path(source), Path(destination)
    if action not in {"backup", "restore"}:
        raise ValueError(f"Unknown action {action}")
    destination.mkdir(parents=True, exist_ok=True)
    exclude = DATA_DIRS | LOCAL_ONLY | {ARCHIVES}
    if include_dataset and (source / "filelist.txt").is_file():
        name = _archive_name(source)
        if action == "backup":
            _archive(source, destination / ARCHIVES / name)
        elif (source / ARCHIVES / name).is_file():
            _restore(source / ARCHIVES / name, destination)
        elif (source / "sliced_audios").is_dir():
            exclude = exclude - DATA_DIRS  # Legacy unarchived backup
        else:
            raise FileNotFoundError("No matching training archive. Restore models only or back up the dataset first.")
    elif include_dataset:
        exclude = exclude - DATA_DIRS  # Pre-extraction experiment

    def ignore(directory, names):
        if Path(directory) != source:
            return []
        return [n for n in names if n in exclude or n.startswith(".packing-") or n.endswith(".tmp")]

    shutil.copytree(source, destination, dirs_exist_ok=True, ignore=ignore)
