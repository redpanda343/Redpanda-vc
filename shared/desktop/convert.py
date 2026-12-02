"""Render prerecorded audio through the CausalVC streaming pipeline."""

import gc
from pathlib import Path

from shared.desktop.paths import AUDIO_SUFFIXES
from shared.tools.causal_voices import VOICE_DEFAULTS


def _parse_output_lpf(value):
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("", "auto"):
        return None
    if text in ("on", "true", "1", "yes"):
        return True
    if text in ("off", "false", "0", "no"):
        return False
    raise ValueError(f"Unsupported output_lpf setting: {value}")


def convert_causal(model, source, target, options=None):
    import numpy as np
    import soundfile as sf
    import torch

    from rvc.configs.config import Config
    from rvc.infer.realtime_engine import db_to_linear
    from shared.tools.causal_realtime import CausalRealtime, SAMPLE_RATE
    from shared.utils import load_audio_infer

    options = dict(options or {})
    model = Path(model)
    source = Path(source)
    target = Path(target)

    settings = {"model_path": str(model), "block_time": 0.04}
    settings.update({key: float(options[key]) for key in VOICE_DEFAULTS if key in options and options[key] is not None})
    if "vowel_smoothing" in options and options["vowel_smoothing"] is not None:
        settings["vowel_smoothing"] = bool(options["vowel_smoothing"])
    if "output_lpf" in options:
        lpf = _parse_output_lpf(options["output_lpf"])
        if lpf is not None:
            settings["output_lpf"] = lpf

    if source.is_dir():
        files = sorted(path for path in source.iterdir() if path.is_file() and path.suffix.lower() in AUDIO_SUFFIXES)
        if not files:
            raise ValueError("No audio files were found in the input folder.")
        target.mkdir(parents=True, exist_ok=True)
    elif source.is_file():
        files = [source]
    else:
        raise FileNotFoundError(f"Input audio not found: {source}")

    fmt = str(options.get("format") or options.get("export_format") or "wav").lower()
    device_name = options.get("device") or Config().device
    stream = None
    written = []
    try:
        with torch.inference_mode():
            stream = CausalRealtime(settings, torch.device(device_name))
            frames = stream.prepare(SAMPLE_RATE)
            delay = round(stream.delay_seconds * SAMPLE_RATE)
            in_gain = np.float32(db_to_linear(settings["input_gain_db"]))
            out_gain = db_to_linear(settings["output_gain_db"])
            for index, path in enumerate(files, 1):
                out = target / f"{path.stem}_converted.{fmt}" if source.is_dir() else target
                print(f"[{index}/{len(files)}] {path.name}", flush=True)
                samples = load_audio_infer(str(path), SAMPLE_RATE).astype(np.float32, copy=False)
                if len(samples) == 0:
                    raise ValueError(f"{path.name} is empty.")
                if index > 1:
                    stream.reset()
                blocks = (len(samples) + delay + frames - 1) // frames
                audio = np.pad(samples, (0, blocks * frames - len(samples)))
                np.multiply(audio, in_gain, out=audio)
                np.clip(audio, -1, 1, out=audio)
                output = np.empty_like(audio)
                for start in range(0, len(audio), frames):
                    span = slice(start, start + frames)
                    output[span] = stream.output_gain(stream.process(audio[span]), out_gain)
                out.parent.mkdir(parents=True, exist_ok=True)
                sf.write(out, output[delay:delay + len(samples)], SAMPLE_RATE)
                written.append(str(out))
    finally:
        del stream
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return written
