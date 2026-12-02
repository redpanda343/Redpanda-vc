"""Which installed voices would gain from an update or a rebuild, and what they would gain.

A voice file records the build recipe it was made with (voice.json "build": {"recipe": N}). When a change
to how voices are built is worth rebuilding for, RECIPE goes up by one and REBUILDS gains an entry saying,
in plain words, what a rebuild brings. A voice made before that shows the entry. That is all the upkeep:
the apps show whatever this file lists (the text is here, in every language the apps speak).

Two other kinds of entry need no recipe:

- "update": something a voice can gain in place, in about a minute, without retraining (each has a check
  on the voice file and an action, see `update_voice`).
- "older_base": a voice whose decoder was laid out differently from the current base's (an older base),
  told apart by a few architecture settings only (ARCH_KEYS), so a voice built with optional extras on the
  current base is not flagged.

Improvements every voice gets without doing anything (runtime changes) are not listed here.

    python -m causalvc.upgrades FILE.cvc ...   print what each voice would gain
"""

from __future__ import annotations

import io
import json
import os
import zipfile
from pathlib import Path

from causalvc import voice as voice_files

#: The build recipe new voices are made with. Raise it (and add an entry to REBUILDS) when a change to
#: the base or the build is worth a rebuild of existing voices.
RECIPE = 1

#: What a rebuild brings, by the recipe that brought it. Plain words, no numbers.
REBUILDS: list[dict] = []

UPDATES = [
    {
        "id": "tone_ref",
        "en": "Brightness matched to this voice's own recordings",
        "ja": "この声の録音に合わせた明るさの調整",
    },
]

OLDER_BASE = {
    "id": "older_base",
    "en": "Built on an older base: a rebuild brings every improvement to the base since",
    "ja": "古いベースで作成されています。作り直すと、それ以降のベースの改善がすべて反映されます",
}

#: The decoder settings that tell one base generation from another (not optional build extras).
ARCH_KEYS = ("content_hz", "expressive", "tone", "exc")

_BASE_ARCH: dict | None = None


def _pickled(archive: zipfile.ZipFile) -> dict:
    """A torch checkpoint's settings and key names, without reading a tensor."""
    from causalvc.merge import _MetadataUnpickler

    pkl = next(name for name in archive.namelist() if name.endswith("data.pkl"))
    data = _MetadataUnpickler(io.BytesIO(archive.read(pkl))).load()
    if not isinstance(data, dict):
        raise ValueError("not a checkpoint")
    return data


def base_arch() -> dict | None:
    """The current default base's ARCH_KEYS settings (None when the base is not on this machine)."""
    global _BASE_ARCH
    if _BASE_ARCH is None:
        try:
            from causalvc.weights import base_folder

            with zipfile.ZipFile(base_folder() / "last.pt") as archive:
                cfg = _pickled(archive).get("cfg") or {}
            _BASE_ARCH = {key: cfg.get(key) for key in ARCH_KEYS}
        except (OSError, zipfile.BadZipFile, StopIteration, ValueError, KeyError):
            return None
    return _BASE_ARCH


def build_record() -> dict:
    """What a new voice file records about its build (no paths: voice files travel)."""
    return {"recipe": RECIPE}


def _text(entry: dict, kind: str) -> dict:
    return {"id": entry["id"], "kind": kind, "en": entry["en"], "ja": entry["ja"]}


def status(path) -> dict:
    """What the voice file at `path` would gain: {"level": "none" | "update" | "rebuild", "tracked": whether
    the file records its build, "items": [{"id", "kind", "en", "ja"}]}. A file that can't be read gains nothing."""
    try:
        meta = voice_files.read_cvc(path)
        with zipfile.ZipFile(path) as archive, archive.open(voice_files.CVC_DECODER) as member, zipfile.ZipFile(member) as decoder:
            data = _pickled(decoder)
    except (voice_files.VoiceFileError, OSError, zipfile.BadZipFile, KeyError, StopIteration, ValueError, EOFError):
        return {"level": "none", "tracked": False, "items": []}
    build = meta.get("build") if isinstance(meta.get("build"), dict) else None
    try:
        recipe = int(build.get("recipe", 0)) if build else 0
    except (TypeError, ValueError):
        recipe = 0
    cfg = data.get("cfg") or {}
    items = [_text(entry, "rebuild") for entry in REBUILDS if recipe < entry["recipe"] <= RECIPE]
    arch = base_arch()
    if arch is not None and {key: cfg.get(key) for key in ARCH_KEYS} != arch:
        items.insert(0, _text(OLDER_BASE, "rebuild"))
    if cfg.get("tone") and not data.get("tone_ref"):
        items.append(_text(UPDATES[0], "update"))
    level = "rebuild" if any(i["kind"] == "rebuild" for i in items) else "update" if items else "none"
    return {"level": level, "tracked": build is not None, "items": items}


def training_audio(speaker: str, root: Path | None = None) -> str | None:
    """The training audio a voice was built from, when its build record is still on this machine and the
    audio is still there (runs/models/*/args.json, as causalvc.build writes it); else None."""
    if root is not None:
        runs_dir = Path(root) / "runs" / "models"
    else:
        runs_dir = Path(os.environ.get("CAUSALVC_RUNS") or (voice_files.ROOT / "runs" / "models"))
    records = sorted(runs_dir.glob("*/args.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for args in records:  # the newest build of that voice first
        try:
            entries = json.loads(args.read_text(encoding="utf-8")).get("voice") or []
        except (OSError, ValueError, AttributeError):
            continue
        for entry in entries if isinstance(entries, list) else []:
            name, sep, audio = str(entry).partition("=")
            if sep and name == speaker and Path(audio).exists():
                return audio
    return None


def update_voice(paths, audio=None, device: str = "cuda:0", backup: Path | None = None) -> list[str]:
    """Bring the voice files `paths` (one voice's checkpoints) up to date in place: whatever "update" items
    they lack, measured from the voice's training `audio`, or estimated from the voice itself without it (a
    voice someone shared). With `backup`, each file is copied into that folder first. Returns the ids of what
    was done."""
    import shutil

    paths = [Path(p) for p in paths]
    wanted = {item["id"] for p in paths for item in status(p)["items"] if item["kind"] == "update"}
    if not wanted:
        return []
    if backup is not None:
        backup.mkdir(parents=True, exist_ok=True)
        for p in paths:
            shutil.copy2(p, backup / p.name)
    done = []
    if "tone_ref" in wanted:
        if voice_files.set_tone_ref([str(p) for p in paths], audio, device) is None:
            raise ValueError("no voiced speech found in the training audio")
        done.append("tone_ref")
    return done


def main(argv=None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    a = ap.parse_args(argv)
    for p in a.paths:
        s = status(p)
        print(f"{Path(p).name}: {s['level']}{'' if s['tracked'] else ' (built before version tracking)'}")
        for item in s["items"]:
            print(f"  [{item['kind']}] {item['en']}")


if __name__ == "__main__":
    main()
