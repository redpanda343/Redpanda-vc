"""Pretrained files the code needs, fetched on first use into weights/.

Each entry has a download address and, where known, the file's SHA-256. A file
already in weights/ is used as it is. CAUSALVC_WEIGHTS points somewhere else.
"""

from __future__ import annotations

import hashlib
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

from filelock import FileLock

ROOT = Path(os.environ.get("REDPANDA_DATA_ROOT") or Path(__file__).resolve().parent.parent).resolve()
FOLDER = Path(os.environ.get("CAUSALVC_WEIGHTS", (ROOT / "models" / "causalvc") if os.environ.get("REDPANDA_DATA_ROOT") else (ROOT / "weights")))

FILES = {
    # The pitch model used to label training audio, from the same place Applio fetches it.
    "rmvpe.pt": (
        "https://huggingface.co/IAHispano/Applio/resolve/main/Resources/predictors/rmvpe.pt",
        "6d62215f4306e3ca278246188607209f09af3dc77ed4232efdd069798c4ec193",
    ),
}


# The v4.5 base a voice is built from: one zip holding these four files (checksums are of the files, not the zip).
# The 24 kHz upsampler keeps up to 5.3 kHz and blocks its mirror images, with steady breath noise above 4 kHz.
BASE_URL = os.environ.get("CAUSALVC_BASE_URL", "https://huggingface.co/buckets/Mojobigbones/cvc/resolve/causalvc-base-v4.5.zip?download=true")
BASE_NAME = "causalvc-base-v4.5"
BASE_FILES = {
    "last.pt": "8c3253b311e724454eebd11e64b8470c734a6bd12aaba70e7e1e24cc2ee470d3",
    "encoder.pt": "4b7d7fe78fe01a94648eaf3216e2a14004da8bd09caf7ae0c6661a3251c26693",
    "pitch.pt": "a4c3f1098cd8592233203129059c93857d8575407edc05faee5b47af0b999636",
    "args.json": "db2ffca0a09e5e83517c6155e987abdf6c4f80ae210fe7942a0835a7bc2e4756",
}

# Redpanda trains on the v4.5 base by default (older checkpoints remain supported for inference/streaming).
PRETRAINED_BASES: dict[str, tuple[str, str, dict[str, str]]] = {}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, label: str) -> None:
    """Fetch url to dest, through a .part file so an interrupted download is never mistaken for a whole one."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    print(f"downloading {label} from {url}", flush=True)
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "causalvc"})) as r, open(part, "wb") as f:
        total, got, shown = int(r.headers.get("Content-Length") or 0), 0, -1
        while chunk := r.read(1 << 20):
            f.write(chunk)
            got += len(chunk)
            pct = 100 * got // total if total else 0
            if pct // 10 != shown and total:
                shown = pct // 10
                print(f"  {pct}% of {total / 1e6:.0f} MB", flush=True)
    part.replace(dest)


def ensure(name: str) -> Path:
    """Path of a pretrained file, downloading it first if it is not there yet."""
    path = FOLDER / name
    if path.is_file():
        return path
    url, digest = FILES[name]
    rvc_pitch = ROOT / "models" / "predictors" / "rmvpe_rvc.pt"
    if name == "rmvpe.pt" and rvc_pitch.is_file() and sha256(rvc_pitch) == digest:
        return rvc_pitch
    download(url, path, name)
    if digest and sha256(path) != digest:
        path.unlink()
        sys.exit(f"{name}: the downloaded file does not match its expected checksum; nothing was kept")
    return path


def base_folder(name: str = "default") -> Path:
    if name in ("default", "v4.5"):
        return FOLDER / BASE_NAME
    if name in PRETRAINED_BASES:
        return FOLDER / PRETRAINED_BASES[name][0]
    raise KeyError(f"unknown pretrained base: {name}")


def ensure_base(name: str = "default") -> Path:
    """Folder holding the pretrained base (last.pt, args.json, encoder.pt, pitch.pt), downloaded on first use."""
    FOLDER.mkdir(parents=True, exist_ok=True)
    with FileLock(FOLDER / ".base.lock"):
        return _ensure_base(name)


def _ensure_base(name: str = "default") -> Path:
    if name in ("default", "v4.5"):
        folder, url, files, archive_name = base_folder(), BASE_URL, BASE_FILES, f"{BASE_NAME}.zip"
    elif name in PRETRAINED_BASES:
        sub, url, files = PRETRAINED_BASES[name]
        folder, archive_name = FOLDER / sub, f"{sub}.zip"
    else:
        sys.exit(f"unknown pretrained base '{name}'")

    if all((folder / f).is_file() for f in files) and (
        not url or sha256(folder / "args.json") == files["args.json"]
    ):
        return folder
    if not url:
        sys.exit(f"the base is not in {folder} and no download address is set (CAUSALVC_BASE_URL)")
    archive = FOLDER / archive_name
    download(url, archive, archive_name)
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        # Take only the expected files, by name, wherever they sit in the archive; nothing else is written.
        members = {Path(m.filename).name: m for m in z.infolist() if not m.is_dir()}
        missing = [f for f in files if f not in members]
        if missing:
            sys.exit(f"{archive.name} does not contain {', '.join(missing)}")
        for fname, digest in files.items():
            print(f"unpacking {fname}", flush=True)
            with z.open(members[fname]) as src, open(folder / fname, "wb") as dst:
                while chunk := src.read(1 << 20):
                    dst.write(chunk)
            if sha256(folder / fname) != digest:
                (folder / fname).unlink()
                sys.exit(f"{fname} in {archive.name} does not match its expected checksum; it was not kept")
    archive.unlink()
    return folder


#: What each app needs (scripts/setup.sh and setup.bat pass the app's name). Every voice runs on the
#: base's encoder and pitch tracker; RMVPE only labels training audio.
NEEDS = {"realtime": (), "training": tuple(FILES)}


if __name__ == "__main__":  # python -m causalvc.weights [realtime|training] : fetch them now (setup)
    app = sys.argv[1] if len(sys.argv) > 1 else "training"
    if app not in NEEDS:
        sys.exit(f"usage: python -m causalvc.weights [{'|'.join(NEEDS)}]")
    for name in NEEDS[app]:
        print(ensure(name))
    print(ensure_base())
