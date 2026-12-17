"""Run the native TPU extractor on sampled slices in an isolated directory."""

import argparse
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shared.tpu_allocator import preload_tcmalloc


def install_allocator():
    """Explicit opt-in for Debian/Ubuntu TPU VMs. Never invoked by the WebUI."""
    import ctypes.util

    if ctypes.util.find_library("tcmalloc_minimal") or ctypes.util.find_library("tcmalloc"):
        return
    if os.geteuid() != 0:
        raise RuntimeError("Install the gperftools TCMalloc runtime with your package manager.")
    subprocess.run(["apt-get", "-qq", "update"], check=True)
    for package in ("libtcmalloc-minimal4t64", "libtcmalloc-minimal4"):
        result = subprocess.run(
            ["apt-cache", "show", package], capture_output=True, text=True
        )
        if f"Package: {package}\n" in result.stdout:
            subprocess.run(
                ["apt-get", "install", "-y", "--no-install-recommends", package, "google-perftools"],
                env={**os.environ, "DEBIAN_FRONTEND": "noninteractive"},
                check=True,
            )
            return
    raise RuntimeError("No gperftools TCMalloc runtime found in the configured repositories.")


def launch(args):
    exp = ROOT / "logs" / args.model
    if not (exp / "sliced_audios").is_dir() or not (exp / "model_info.json").is_file():
        raise FileNotFoundError(f"Missing preprocessed experiment: {exp}")
    if args.install_tcmalloc:
        install_allocator()
    with tempfile.TemporaryDirectory(prefix="rvc-tpu-") as temp:
        scratch = Path(temp)
        # Only link existing weight files. Any download or replacement stays in scratch.
        for rel in ("predictors/rmvpe_rvc.pt", "embedders/contentvec/config.json",
                    "embedders/contentvec/pytorch_model.bin"):
            source = ROOT / "models" / rel
            link = scratch / "models" / rel
            link.parent.mkdir(parents=True, exist_ok=True)
            if source.is_file():
                link.symlink_to(source)
            elif rel.startswith("predictors/"):
                raise FileNotFoundError(source)
        env = dict(os.environ, TMPDIR=temp, NUMBA_CACHE_DIR=temp, MPLCONFIGDIR=temp,
                   MPLBACKEND="Agg", OPENBLAS_NUM_THREADS="1", PYTHONPATH=str(ROOT),
                   TORCH_DEVICE_BACKEND_AUTOLOAD="1", RVC_TPU_MODE="defer_and_fuse",
                   TORCH_TPU_DEFER_AND_FUSE="1",
                   TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT=str(scratch / "tpu_cache"))
        env.pop("RVC_TPU_DISABLE_AUTOLOAD", None)
        env.setdefault("OMP_NUM_THREADS", "8")
        env.setdefault("MKL_NUM_THREADS", "8")
        preload_tcmalloc(env)
        if args.install_tcmalloc and "tcmalloc" not in env.get("LD_PRELOAD", ""):
            raise RuntimeError("Cannot preload TCMalloc. Check LD_PRELOAD and RVC_TPU_TCMALLOC.")
        cmd = [sys.executable, "-B", "-u", str(Path(__file__).resolve()), *sys.argv[1:]]
        # Worker mode is internal. The worker must never run against a training directory.
        env["RVC_BENCHMARK_SCRATCH"] = temp
        if args.compare:
            results = {}
            for mode in ("standard", "overlap", "compact"):
                print(f"\n===== {mode} =====", flush=True)
                env["RVC_TPU_PITCH_MODE"] = mode
                subprocess.run(cmd, cwd=temp, env=env, check=True)
                report = json.loads((scratch / "result.json").read_text())
                if report["matches"]:
                    results[mode] = report["rate"]
                if mode != "standard":
                    shutil.rmtree(scratch / "candidate")
            baseline = results["standard"]
            print("\nWarm throughput for modes that passed output comparison:")
            for name, rate in results.items():
                print(f"{name}: {rate:.2f} clips/s ({rate/baseline:.2f}x standard)")
            winner = max(results, key=results.get)
            if results[winner] < 1.05 * baseline:
                winner = "standard"
            print(f"Suggested RVC_TPU_PITCH_MODE={winner} (5% minimum speedup). No settings changed.")
        else:
            subprocess.run(cmd, cwd=temp, env=env, check=True)
    print("Removed temporary outputs and benchmark caches.", flush=True)


def matches_reference(arrays, paths):
    """Compare actual saved output, including quantized pitch and voiced decisions."""
    import numpy as np

    a, b, c = arrays
    ra, rb, rc = (np.load(path, allow_pickle=False) for path in paths)
    return (
        (a.dtype, b.dtype, c.dtype) == (ra.dtype, rb.dtype, rc.dtype)
        and np.array_equal(a, ra)
        and np.array_equal(b > 0, rb > 0)
        and np.allclose(b, rb, rtol=0, atol=0.01)
        and np.array_equal(c, rc)
    )


def benchmark(args):
    import libtpu

    library = getattr(libtpu, "get_library_path", lambda: None)()
    if library and Path(library).is_file():
        os.environ["TPU_LIBRARY_PATH"] = str(library)
    loaded = "libtcmalloc" in Path("/proc/self/maps").read_text()
    print("TCMalloc mapped in worker:", loaded)
    if args.install_tcmalloc and not loaded:
        raise RuntimeError("The dynamic loader did not load TCMalloc.")
    from shared import file_hash, tpu
    file_hash.CACHE_PATH = str(Path.cwd() / "hashes.json")
    import numpy as np
    import torch
    from shared.extract import extract as ex

    device = tpu.device()
    x = torch.ones((2, 2), device=device)
    if x.device.type != "tpu" or float((x + x).sum().cpu()) != 8:
        raise RuntimeError("TPU check failed.")
    tpu.sync()
    print(tpu.get_tpu_info(), device, "| logical CPUs:", len(os.sched_getaffinity(0)))
    exp = ROOT / "logs" / args.model
    info = json.loads((exp / "model_info.json").read_text())
    version = info.get("version") or "v2"
    suffix = "." + info["dataset_format"].lower()
    src = exp / "sliced_audios"
    names = sorted(n for n in os.listdir(src) if n.endswith(suffix))
    sample = random.Random(42).sample(names, args.count)
    comparing = args.compare and os.environ["RVC_TPU_PITCH_MODE"] != "standard"
    out_dir = Path("candidate" if comparing else "reference")
    manifest = Path("sample.json")
    if comparing:
        if sample != json.loads(manifest.read_text()):
            raise RuntimeError("Slice list changed between runs.")
    elif args.compare:
        manifest.write_text(json.dumps(sample))
    for d in ("f0", "f0_voiced", "extracted"):
        (out_dir / d).mkdir(parents=True)
    files = [
        (str(src / n), *(str(out_dir / d / f"{i}.npy") for d in ("f0", "f0_voiced", "extracted")))
        for i, n in enumerate(sample)
    ]
    print(f"Sample: {len(files):,}/{len(names):,} slices | {version} | {suffix}")

    # Time the actual calls, including CPU work and transfers back to NumPy.
    stats = {"RMVPE": [], "ContentVec": []}

    def timed(name, fn):
        def measure(obj, audios, *pos, **kw):
            if not stats[name]:
                if name == "RMVPE":
                    net = obj.model.model.model
                    modules = [net.unet, net.cnn]
                else:
                    modules = [obj]
                if any(next(m.parameters()).device.type != "tpu" for m in modules):
                    raise RuntimeError(f"{name} placement failed.")
                print(name, "on TPU | first call may compile")
                if args.compare and name == "RMVPE":
                    # Compile the short shape before timing later chunks, even
                    # when the size-sorted first chunk only contains long clips.
                    short = [np.zeros(48000, dtype=np.float32)]
                    fn(obj, short, *pos, **kw)
                    tpu.sync()
            begin = time.perf_counter()
            result = fn(obj, audios, *pos, **kw)
            now = time.perf_counter()
            stats[name].append((now - begin, now, len(audios), time.process_time()))
            return result
        return measure

    ex.FeatureInput.compute_f0_batch = timed("RMVPE", ex.FeatureInput.compute_f0_batch)
    ex.extract_embedding_features_batch = timed("ContentVec", ex.extract_embedding_features_batch)

    class Progress:
        units = 0

        def set_description(self, text):
            print(text)

        def update(self, n):
            self.units += n
            if self.units % 256 == 0 or self.units == 2 * args.count:
                print(f"{self.units // 2}/{args.count} saved | {time.perf_counter()-start:.1f}s")

    start = time.perf_counter()
    # Exercise the same bare "tpu" selection as the WebUI.
    ex.run_unified_extraction(files, ex.resolve_extraction_devices("tpu"), "rmvpe",
                              "contentvec", version, 24, Progress())
    tpu.sync()
    end = time.perf_counter()
    cpu = time.process_time()
    dim = ex.get_embedding_metadata("contentvec", version)["feature_dim"]
    size = mismatches = 0
    for name, *paths in files:
        a, b, c = [np.load(p, allow_pickle=False) for p in paths]
        if (a.shape != b.shape or b.ndim != 1 or not b.size or not np.isfinite(b).all()
                or (b < 0).any() or not np.issubdtype(a.dtype, np.integer)
                or a.min() < 1 or a.max() > 255 or c.ndim != 2 or not c.size
                or c.shape[1] != dim or not np.isfinite(c).all()):
            raise ValueError(f"Invalid output for {name}")
        if comparing:
            refs = [Path("reference") / Path(p).relative_to(out_dir) for p in paths]
            if not matches_reference((a, b, c), refs):
                if mismatches == 0:
                    print(f"First output mismatch: {name}")
                mismatches += 1
        size += sum(os.path.getsize(p) for p in paths)

    if comparing:
        print(f"Reference comparison: {mismatches:,}/{args.count:,} mismatches")
        if mismatches:
            print("EXCLUDED: outputs differ from standard extraction.")
    print(f"Validated {args.count:,} output sets | {end-start:.2f}s including load and first calls")
    for name, calls in stats.items():
        print(f"{name}: first {calls[0][0]:.2f}s | remaining {sum(r[0] for r in calls[1:]):.2f}s")
    _, first, count, cpu_first = stats["ContentVec"][0]
    if count < args.count:
        rate = (args.count - count) / (end - first)
        print(f"After first chunk: {rate:.2f} clips/s | {(cpu-cpu_first)/(end-first):.1f} avg CPU cores")
        print(f"Projected full extraction: {len(names)/rate/3600:.2f} hours")
    if args.compare:
        if count >= args.count:
            raise ValueError("Comparison needs more than one chunk.")
        Path("result.json").write_text(json.dumps({"matches": mismatches == 0, "rate": rate}))
    disk = os.statvfs(exp)
    print(f"Projected file data: {size*len(names)/args.count/2**30:.2f} GiB in {3*len(names):,} files")
    print(f"Free before cleanup: {disk.f_bavail*disk.f_frsize/2**30:.1f} GiB | {disk.f_favail:,} inodes")
    if disk.f_bavail * disk.f_frsize < size * len(names) / args.count:
        print("WARNING: free space is below the projected size of a fresh extraction.")
    if disk.f_files and disk.f_favail < 3 * len(names):
        print("WARNING: free inodes are below the projected file count for a fresh extraction.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--compare", action="store_true",
                        help="Time standard/overlap/compact on the same slices and check outputs.")
    parser.add_argument("--install-tcmalloc", action="store_true",
                        help="Install gperftools on a Colab VM if missing and require TCMalloc.")
    options = parser.parse_args()
    if options.count < 1 or not options.model or options.model in (".", "..") or Path(options.model).name != options.model:
        parser.error("Provide a model folder name and a positive count.")
    if options.compare and options.count < 64:
        parser.error("--compare requires at least 64 clips.")
    scratch_path = os.environ.pop("RVC_BENCHMARK_SCRATCH", None)
    if scratch_path is None:
        launch(options)
    elif Path(scratch_path).resolve() == Path.cwd() and Path.cwd().name.startswith("rvc-tpu-"):
        benchmark(options)
    else:
        raise RuntimeError("Invalid diagnostic working directory.")
