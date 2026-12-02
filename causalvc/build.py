"""Build a voice from a folder (or one file) of the target's speech.

    PYTHONPATH=$PWD .venv/bin/python -m causalvc.build --name Kira --audio /path/to/audio

Fine-tunes a base decoder on that audio alone and writes
a voice at every checkpoint, as one self-contained file that can be copied to
another machine: runs/models/voice-NAME/voices/NAME-STEPs.cvc (also installed in
--app-models/NAME/NAME-STEPs.cvc when given), so NAME-1000s, NAME-2000s and so on can be
compared. The audio needs no preparation: any sample rate, any length, pauses left in.

Ctrl-C (or a terminate signal) saves a checkpoint before stopping, and running
the same command again resumes from it. --restart starts over instead.
--base takes a run folder, or the name of a folder under custom-base/.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

if sys.platform != "win32":  # PyTorch supports this only on Linux
    # Let the CUDA allocator grow its blocks instead of keeping fixed ones: a build at batch 16 on a
    # 16 GB card otherwise loses a few hundred MB to fragmentation and runs out with the desktop's share
    # taken. Set before torch is imported; a value the user set themselves is kept.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ROOT = Path(os.environ.get("REDPANDA_DATA_ROOT") or Path(__file__).resolve().parent.parent).resolve()
RUNS = Path(os.environ.get("CAUSALVC_RUNS") or (ROOT / "runs" / "models")).resolve()
DEFAULT_BASES: tuple[str, ...] = ()
LOCAL_BASES: dict[str, tuple[str, ...]] = {}
BASE_ALIASES: dict[str, str] = {
    "v4.5": "default",
}
CUSTOM = (ROOT / "models" / "custom-base") if os.environ.get("REDPANDA_DATA_ROOT") else (ROOT / "custom-base")


def bases() -> dict[str, Path]:
    """Bases a voice can start from: default (v4.5), then custom-base/ folders."""
    from causalvc.weights import PRETRAINED_BASES, base_folder

    local = next((ROOT / b for b in DEFAULT_BASES if (ROOT / b / "last.pt").is_file()), None)
    found = {"default": local if local is not None else base_folder()}
    for name in PRETRAINED_BASES:
        loc = next((ROOT / b for b in LOCAL_BASES.get(name, ()) if (ROOT / b / "last.pt").is_file()), None)
        found[name] = loc if loc is not None else base_folder(name)
    if CUSTOM.is_dir():
        for d in sorted(CUSTOM.iterdir()):
            if (d / "last.pt").is_file() and (d / "args.json").is_file():
                found[d.name] = d
    return found


def resolve_base(value: str) -> Path:
    from causalvc.weights import PRETRAINED_BASES, ensure_base

    value = BASE_ALIASES.get(value, value)
    known = bases()
    path = known.get(value) or Path(value)
    if value == "default" and not (path / "last.pt").is_file():
        path = ensure_base()
    elif value in PRETRAINED_BASES and not ((path / "last.pt").is_file() and (path / "args.json").is_file()):
        path = ensure_base(value)
    if not (path / "last.pt").is_file() or not (path / "args.json").is_file():
        raise SystemExit(f"base '{value}' not found: expected last.pt and args.json in {path} (known bases: {', '.join(known)})")
    return path


def checkpoint_step(run_dir: Path) -> int | None:
    """Step of the run's last checkpoint, or None when there is none to resume."""
    import torch

    last = run_dir / "last.pt"
    if not last.is_file():
        return None
    try:
        return int(torch.load(last, map_location="cpu", weights_only=False)["step"])
    except Exception:
        return None


def make_index(run_dir: Path, encoder: str, audio: str, device: str) -> None:
    """The voice's index (causalvc.index) in run_dir/index.pt, made once; every checkpoint's .cvc
    carries it. A voice without one still works (its Index slider just does nothing)."""
    target = run_dir / "index.pt"
    if target.is_file():
        return
    try:
        import torch

        from causalvc.index import build
        from causalvc.infer import load_encoder

        print("making the voice's index", flush=True)
        enc = load_encoder(str(ROOT / encoder) if not Path(encoder).is_absolute() else encoder, device)
        data = build(enc, audio, device)
        del enc
        torch.cuda.empty_cache()
        run_dir.mkdir(parents=True, exist_ok=True)
        target.with_suffix(".part").write_bytes(data)
        target.with_suffix(".part").replace(target)
    except Exception as error:  # noqa: BLE001 - the voice itself matters more than its index
        print(f"no index for this voice ({error})", flush=True)


def make_tone_ref(run_dir: Path, audio: str, device: str) -> None:
    """The voice's average tone (causalvc.stream.tone_reference) in run_dir/tone_ref.json, measured once; every
    checkpoint's decoder carries it, and the runtime's tone lift aims at it."""
    target = run_dir / "tone_ref.json"
    if target.is_file():
        return
    try:
        import torch

        from causalvc.stream import tone_reference

        print("measuring the voice's tone", flush=True)
        ref = tone_reference(audio, device)
        torch.cuda.empty_cache()
        if ref is not None:
            run_dir.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(ref), encoding="utf-8")
    except Exception as error:  # noqa: BLE001 - without it the runtime falls back to its studio tone
        print(f"no tone reference for this voice ({error})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--audio", required=True, help="folder or file of the target voice")
    ap.add_argument("--base", default="default", help="'default', a folder name under custom-base/, or a path to a base run")
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--save-every", type=int, default=1000, help="steps between checkpoints (default: 1000)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--restart", action="store_true", help="ignore an existing checkpoint for this name and start over")
    ap.add_argument("--perturb", type=float, default=0.0, help="experimental: see causalvc.decoder.train")
    ap.add_argument("--exc", help="override base excitation mode (default: bandlimit when base is full, else base's)")
    ap.add_argument("--smooth-in", default=None, help="override base input smoothing (default: cp when base has none)")
    ap.add_argument("--index-bank", type=int, default=0, help="content frames kept for index-aware training (default 0 on voice builds)")
    ap.add_argument("--energy-loss", type=float, default=0.0, help="experimental: see causalvc.decoder.train")
    ap.add_argument("--tilt-loss", type=float, default=None, help="per-vowel spectral balance loss (see causalvc.decoder.train); default: the base's")
    ap.add_argument("--h-smooth", type=float, default=None, help="smoother held vowels (see causalvc.decoder.train); default: the base's")
    ap.add_argument("--ps-loudness", action=argparse.BooleanOptionalAction, default=None, help="train on pitch-synchronous loudness, as conversion uses (default: on; --no-ps-loudness for the old plain 10 ms RMS)")
    ap.add_argument("--decorr", type=float, default=0.0, help="experimental: see causalvc.decoder.train")
    ap.add_argument("--noise-aug", type=float, default=0.0, help="experimental: see causalvc.decoder.train")
    ap.add_argument("--colour-aug", type=float, default=0.0, help="share of inputs given a random microphone colour (the training window uses 0.5); see causalvc.decoder.train")
    ap.add_argument("--base-reg", type=float, default=None, help="L2-SP anchor weight toward base shared layers (default: 25 on expressive bases, else 0)")
    ap.add_argument("--ema", type=float, default=0.0, help="save a moving average of the decoder's weights (the training window uses 0.999); see causalvc.decoder.train")
    ap.add_argument("--bf16", action="store_true", help="train in bfloat16, about 1.5x faster at the same quality (the training window always passes it); see causalvc.decoder.train")
    ap.add_argument("--run", help="run folder name under runs/models (default voice-NAME)")
    ap.add_argument("--app-models", help="a realtime app's models folder to register the voice in (the bundled app's is realtime/models)")
    a = ap.parse_args()

    if not Path(a.audio).exists():
        raise SystemExit(f"audio not found: {a.audio}")
    from causalvc.progress import stop_before_training

    run = a.run or f"voice-{a.name}"
    run_dir = RUNS / run
    stop_file = Path(os.environ.get("CAUSALVC_STOP_FILE", run_dir / "stop"))
    if stop_before_training(stop_file):
        return
    base_dir = resolve_base(a.base)
    if stop_before_training(stop_file):
        return
    base = json.loads((base_dir / "args.json").read_text())

    def beside(name: str, fallback: str) -> str:
        """A file shipped inside the base folder, if it is there; otherwise the path the base was trained with."""
        own = base_dir / name
        if not own.is_file():
            return fallback
        own = own.resolve()
        return str(own.relative_to(ROOT)) if own.is_relative_to(ROOT) else str(own)

    encoder = beside("encoder.pt", base["encoder"])
    pitch_own = beside("pitch.pt", "")

    def register(step: int, decoder: Path) -> None:
        """Turn one checkpoint into a voice of its own, NAME-STEPs.cvc: one file that needs nothing else from this machine."""
        from causalvc.upgrades import build_record
        from causalvc.voice import export_cvc, install, own_parts, voice_folder

        label = f"{a.name}-{step}s"
        tone_ref = run_dir / "tone_ref.json"
        if tone_ref.is_file():  # the voice's own tone, for the runtime's tone lift
            import torch

            ck = torch.load(decoder, map_location="cpu")
            ck["tone_ref"] = json.loads(tone_ref.read_text(encoding="utf-8"))
            torch.save(ck, decoder)
        index = run_dir / "index.pt"
        parts = own_parts({"encoder": encoder, **({"pitch": pitch_own} if pitch_own else {})}, [base_dir, ROOT], decoder)
        made = export_cvc(decoder, a.name, run_dir / "voices" / f"{label}.cvc", label,
                          index.read_bytes() if index.is_file() else None, parts=parts, build=build_record())
        decoder.unlink(missing_ok=True)  # the voice's own copy (this voice only) replaces the checkpoint's
        if a.app_models:
            install(made, voice_folder(Path(a.app_models), a.name) / made.name)  # the same file, in the voice changer's folder for this voice
        print(f"voice {label} ready: {made}" + (f" (installed in {voice_folder(Path(a.app_models), a.name)})" if a.app_models else ""), flush=True)

    done = None if a.restart else checkpoint_step(run_dir)
    if done is not None and done >= a.steps:
        print(f"{run} is already trained to step {done}; raise --steps to continue or pass --restart", flush=True)
        return
    if done is not None:
        print(f"resuming {run} from step {done}", flush=True)
    index_bank = max(0, a.index_bank)
    exc = a.exc or ("bandlimit" if base.get("exc", "full") == "full" else base["exc"])
    smooth_in = (base.get("smooth_in") or "cp") if a.smooth_in is None else a.smooth_in
    argv = ["--name", run, "--out", str(RUNS), "--encoder", encoder,
            "--disc", str(base["disc"]), "--bands", str(base["bands"]), "--lookahead", str(base["lookahead"]),
            "--channels", str(base["channels"]), "--dim", str(base["dim"]), "--exc", exc,
            "--batch", str(a.batch), "--lr", "1e-4", "--stft-loss", "20", "--steps", str(a.steps),
            "--save-every", str(a.save_every or 1000), "--device", a.device,
            "--voice", f"{a.name}={a.audio}", "--only", a.name, "--index-bank", str(index_bank),
            "--perturb", str(a.perturb), "--energy-loss", str(a.energy_loss), "--decorr", str(a.decorr), "--noise-aug", str(a.noise_aug)]
    argv += ["--resume"] if done is not None else ["--init", str((base_dir / "last.pt").resolve())]
    argv += ["--rates", *(str(r) for r in base["rates"])] if base.get("rates") else []
    argv += ["--antialias"] if base.get("antialias") else []
    argv += ["--snake"] if base.get("snake") else []
    argv += ["--silu"] if base.get("silu") else []
    argv += ["--aa-filter", str(base["aa_filter"])] if base.get("aa_filter", 1) != 1 else []
    argv += ["--aa-ups-only"] if base.get("aa_ups_only") else []
    argv += ["--aa-res-min-hz", str(base["aa_res_min_hz"])] if base.get("aa_res_min_hz") else []
    argv += ["--aa-ups-min-hz", str(base["aa_ups_min_hz"])] if base.get("aa_ups_min_hz") else []
    argv += ["--aa-ups-keep-hz", str(base["aa_ups_keep_hz"])] if base.get("aa_ups_keep_hz") else []
    argv += ["--vocoder", "spec", "--spec-ch", str(base["spec_ch"]), "--spec-blocks", str(base["spec_blocks"]), "--spec-sr", str(base.get("spec_sr", 48000)),
                                      "--spec-lifter-ms", str(base.get("spec_lifter_ms", 0.0)),
                                      "--spec-minphase-ms", str(base.get("spec_minphase_ms", 0.0)),
                                      "--spec-causal-ms", str(base.get("spec_causal_ms", 0.0))] if base.get("vocoder") == "spec" else []
    argv += ["--soft-act", str(base["soft_act"])] if base.get("soft_act") else []
    argv += ["--glide-next"] if base.get("glide_next") else ["--glide"] if base.get("glide") else []
    argv += ["--smooth-in", smooth_in] if smooth_in else []
    argv += ["--tone", str(base["tone"])] if base.get("tone") else []
    argv += ["--expressive"] if base.get("expressive") else []
    tilt = base.get("tilt_loss", 0.0) if a.tilt_loss is None else a.tilt_loss
    argv += ["--tilt-loss", str(tilt)] if tilt else []
    h_smooth = base.get("h_smooth", 0.0) if a.h_smooth is None else a.h_smooth
    argv += ["--h-smooth", str(h_smooth)] if h_smooth else []
    argv += ["--ps-loudness"] if a.ps_loudness is not False else []  # what conversion uses (ADR 0002)
    argv += ["--aper"] if base.get("aper") else []
    breathy = base.get("aper") or base.get("vowel_breath")  # bases whose vowels were asked for fresh noise
    argv += ["--vowel-breath"] if base.get("vowel_breath") and a.decorr else []  # it rides on --decorr's second render
    argv += ["--breath-from", str(base["breath_from"])] if breathy and base.get("breath_from", 4000.0) != 4000.0 else []
    argv += ["--breath-bands", base["breath_bands"]] if base.get("aper") and base.get("breath_bands", "coarse") != "coarse" else []
    argv += ["--breath-cap", str(base["breath_cap"])] if breathy and base.get("breath_cap") and a.decorr else []  # needs --decorr
    argv += ["--crossfade"] if base.get("aper") and base.get("crossfade") else []
    argv += ["--steady-breath"] if base.get("aper") and base.get("steady_breath") else []  # else the voice follows the input's breath
    argv += ["--breath-flat", str(base["breath_flat"])] if breathy and base.get("breath_flat") and a.decorr else []
    argv += ["--base-reg", str(max(0.0, a.base_reg))] if a.base_reg is not None else []
    argv += ["--bf16"] if a.bf16 else []
    argv += ["--colour-aug", str(a.colour_aug)] if a.colour_aug else []
    argv += ["--ema", str(a.ema)] if a.ema else []
    if stop_before_training(stop_file):
        return
    make_index(run_dir, encoder, a.audio, a.device)
    if stop_before_training(stop_file):
        return
    make_tone_ref(run_dir, a.audio, a.device)
    if stop_before_training(stop_file):
        return
    from causalvc.decoder import train

    sys.argv = [sys.argv[0], *argv]
    train.main(on_save=register, stop_file=stop_file, default_base_reg=25.0 if base.get("expressive") else 0.0)


if __name__ == "__main__":
    main()
