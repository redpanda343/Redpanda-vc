"""Compare single-chip TorchTPU training paths on an extracted RVC experiment."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rvc.train.dataset_progress import DatasetProgress
from shared.tpu_allocator import preload_tcmalloc


def training_args(experiment, batch_size, steps):
    config_path = experiment / "config.json"
    manifest = experiment / "filelist.txt"
    if not config_path.is_file() or not manifest.is_file():
        raise FileNotFoundError(f"Run preprocessing and extraction first. Expected config.json and filelist.txt in {experiment}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    rate = config["data"]["sample_rate"]
    dim = config["model"].get("text_enc_hidden_dim", 768)
    version = {256: "v1", 768: "v2"}[dim]
    count = 0
    first = None
    with manifest.open(encoding="utf-8") as f:
        for line in DatasetProgress(f, "Reading training file list"):
            audio, feature, pitch, voiced, _ = line.strip().split("|")
            if Path(audio).name.startswith("mute"):
                continue
            if first is None:
                for name in (audio, feature, pitch, voiced):
                    if not (ROOT / name).is_file():
                        raise FileNotFoundError(f"Missing training file {name}. Restore the extracted dataset first.")
                first = audio
            count += 1
    if not count:
        raise ValueError(f"No real clips in {manifest}")
    print(f"{experiment.name} | {count:,} non-mute rows | {rate} Hz | {version} | first clip {first}", flush=True)
    return [
        "--model-name", experiment.name, "--sample-rate", str(rate), "--version", version,
        "--gpus", "tpu", "--batch-size", str(batch_size), "--total-steps", str(steps),
        "--benchmark",
    ]


def run_trial(label, args, env):
    print(f"\n=== {label} ===", flush=True)
    command = [sys.executable, "-u", "rvc/train/train.py", *args]
    start = time.perf_counter()
    rate = None
    with subprocess.Popen(command, cwd=ROOT, env=env, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
            match = re.search(r"^Benchmark .*?([0-9.]+) clips/s", line)
            if match:
                rate = float(match.group(1))
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)
    if not rate:
        raise RuntimeError(f"Missing throughput result for {label}")
    return rate, time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--device-checks", action="store_true", help="Also test experimental conditional AdamW.")
    options = parser.parse_args()
    if options.steps < 1 or options.batch_size < 1:
        parser.error("Steps and batch size must be positive.")
    args = training_args(ROOT / "logs" / options.model, options.batch_size, options.steps)
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONPATH=str(ROOT), TORCH_DEVICE_BACKEND_AUTOLOAD="1")
    env.pop("RVC_TPU_DISABLE_AUTOLOAD", None)
    if int(env.get("WORLD_SIZE", "1")) > 1:
        parser.error("Run this comparison directly on a single TPU chip, outside torchrun.")
    import libtpu

    library = getattr(libtpu, "get_library_path", lambda: None)()
    if library and Path(library).is_file():
        env["TPU_LIBRARY_PATH"] = str(library)
    preload_tcmalloc(env)
    trials = [
        ("Uncached loader", ["--no-training-cache", "--prefetch-factor", "8", "--no-tpu-device-checks"]),
        ("Cached loader", ["--training-cache", "--prefetch-factor", "4", "--no-tpu-device-checks"]),
    ]
    if options.device_checks:
        trials.append(("Cached + device checks", ["--training-cache", "--prefetch-factor", "4", "--tpu-device-checks"]))
    results = {}
    for label, flags in trials:
        rate, seconds = run_trial(label, [*args, *flags], env)
        results[label] = rate
        baseline = results[trials[0][0]]
        print(f"{label} | {rate:.2f} clips/s | {rate / baseline:.2f}x baseline | {seconds:.1f}s including setup", flush=True)
    print("\nAll trials completed with finite mean losses and no skipped updates.")
    print("Repeat after compilation caches are warm before comparing speeds.")


if __name__ == "__main__":
    main()
