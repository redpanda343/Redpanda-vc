import os
import sys

os.environ["USE_LIBUV"] = "0" if sys.platform == "win32" else "1"
now_dir = os.getcwd()
if now_dir not in sys.path:
    sys.path.append(now_dir)

from shared.tpu import (
    DEFAULT_TPU_PAD_TO_FRAMES,
    INSTALL_HINT as TPU_INSTALL_HINT,
    autocast_context,
    bf16_supported as tpu_bf16_supported,
    device as tpu_device,
    disable_child_autoload as disable_tpu_child_autoload,
    distributed_backend as tpu_distributed_backend,
    fork_rng_context,
    get_rng_state as get_tpu_rng_state,
    require_tpu,
    seed_tpu_only,
    set_rng_state as set_tpu_rng_state,
    sync as tpu_sync,
    torchrun_active,
    tpu_available,
    tpu_mode,
)

import argparse
import faulthandler
import glob
import inspect
import json
import logging
import math
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from random import randint

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from tqdm import tqdm

from rvc.train.losses import discriminator_loss, feature_loss, generator_loss, kl_loss
from rvc.train.performance import (
    add_performance_arguments,
    compile_models,
    configure_cuda,
    enable_nccl_diagnostics,
    report_nccl_peers,
    tune_bucket_size,
)
from rvc.train.mel_processing import (
    MultiScaleMelSpectrogramLoss,
    mel_spectrogram_torch,
    spec_to_mel_torch,
    spectrogram_torch,
)
from rvc.train.utils import (
    HParams,
    load_checkpoint,
    plot_spectrogram_to_numpy,
    save_checkpoint,
    summarize,
)

from rvc.algorithm import commons
from rvc.train.process.extract_model import extract_model

VOCODERS = ("HiFi-GAN", "RefineGAN")
LR_SCHEDULES = ("exponential", "cosine")
BUCKET_BOUNDARIES = (100, 200, 300, 400, 500, 600, 700, 800, 900)
LATEST_CHECKPOINT_SUFFIX = 2333333
BENCHMARK_WARMUP = 10
DEFAULT_DDP_BUCKET_CAP_MB = 50
DEFAULT_WARMUP_STEPS = 0
DEFAULT_GRAD_CLIP_NORM = 0.0
DEFAULT_WEIGHT_DECAY = 0.01

# experimental settings
randomized = True
d_lr_coeff = 1.0
g_lr_coeff = 1.0
d_step_per_g_step = 1
bf16_adamw = False

torch.backends.cudnn.deterministic = False

logging.getLogger("torch").setLevel(logging.ERROR)


class AsyncInferenceExporter:
    def __init__(self, device):
        self.device = device
        self.executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="inference-export"
        )
        self.export_future = None
        self.staging_future = None
        self.copy_stream = (
            torch.cuda.Stream(device=device) if device.type == "cuda" else None
        )

    @staticmethod
    def _export_staged(snapshot, copy_event, staging_future, export_args):
        if copy_event is not None:
            try:
                copy_event.synchronize()
            except Exception as error:
                staging_future.set_exception(error)
                raise
            staging_future.set_result(None)
        return extract_model(ckpt=snapshot, **export_args)

    def _stage_cuda(self, state_dict, export_dtype):
        snapshot = {}
        current_stream = torch.cuda.current_stream(self.device)
        try:
            with torch.cuda.stream(self.copy_stream):
                self.copy_stream.wait_stream(current_stream)
                for key, value in state_dict.items():
                    if "enc_q" in key:
                        continue
                    value = value.detach()
                    dtype = export_dtype if value.is_floating_point() else value.dtype
                    staged = torch.empty_like(
                        value, device="cpu", dtype=dtype, pin_memory=True
                    )
                    staged.copy_(value, non_blocking=True)
                    snapshot[key] = staged
                copy_event = torch.cuda.Event()
                copy_event.record(self.copy_stream)
        except Exception:
            self.copy_stream.synchronize()
            raise
        return snapshot, copy_event

    @staticmethod
    def _stage_synchronous(state_dict, export_dtype):
        staged = {}
        for key, value in state_dict.items():
            if "enc_q" in key:
                continue
            cpu_val = value.detach().to(device="cpu", copy=True)
            if cpu_val.is_floating_point() and cpu_val.dtype != export_dtype:
                cpu_val = cpu_val.to(dtype=export_dtype)
            staged[key] = cpu_val
        return staged

    def submit(self, state_dict, export_dtype, **export_args):
        self.wait_for_completion()
        if self.device.type == "cuda":
            snapshot, copy_event = self._stage_cuda(state_dict, export_dtype)
            staging_future = Future()
        else:
            snapshot = self._stage_synchronous(state_dict, export_dtype)
            copy_event = None
            staging_future = Future()
            staging_future.set_result(None)
        self.staging_future = staging_future
        try:
            self.export_future = self.executor.submit(
                self._export_staged,
                snapshot,
                copy_event,
                staging_future,
                dict(export_args, export_dtype=export_dtype),
            )
        except Exception:
            if copy_event is not None:
                copy_event.synchronize()
            self.staging_future = None
            raise

    def wait_for_staging(self):
        if self.staging_future is not None:
            self.staging_future.result()
        self.raise_if_failed()

    def raise_if_failed(self):
        if self.export_future is not None and self.export_future.done():
            self.wait_for_completion()

    def wait_for_completion(self):
        export_future = self.export_future
        if export_future is None:
            return
        try:
            export_future.result()
        finally:
            self.export_future = None
            self.staging_future = None

    def close(self):
        if self.executor is None:
            return
        try:
            self.wait_for_completion()
        finally:
            self.executor.shutdown(wait=True, cancel_futures=False)
            self.executor = None


class GeneratorEMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.updates = 0
        live = {
            key: value
            for key, value in model.state_dict().items()
            if "enc_q" not in key
        }
        self.weights = {key: value.clone() for key, value in live.items()}
        float_keys = [key for key, value in live.items() if value.is_floating_point()]
        self.live_floats = [live[key] for key in float_keys]
        self.ema_floats = [self.weights[key] for key in float_keys]
        self.use_foreach = not (
            self.ema_floats and self.ema_floats[0].device.type == "tpu"
        )
        self.copied = [
            (self.weights[key], value)
            for key, value in live.items()
            if not value.is_floating_point()
        ]

    @torch.no_grad()
    def update(self):
        self.updates += 1
        beta = self.decay
        decay = beta * (1 - beta ** (self.updates - 1)) / (1 - beta**self.updates)
        weight = 1 - decay
        if self.use_foreach:
            torch._foreach_lerp_(self.ema_floats, self.live_floats, weight)
        else:
            for ema_tensor, live_tensor in zip(self.ema_floats, self.live_floats):
                ema_tensor.lerp_(live_tensor, weight)
        for target, value in self.copied:
            target.copy_(value)

    def state_dict(self):
        return {"updates": self.updates, "weights": self.weights}

    @torch.no_grad()
    def load_state_dict(self, state):
        weights = state["weights"]
        if weights.keys() != self.weights.keys():
            raise ValueError("the saved EMA weights do not match the generator")
        for key, value in weights.items():
            self.weights[key].copy_(value)
        self.updates = int(state["updates"])


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description="Train an RVC voice model.")
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--sample-rate", type=int, required=True)
    parser.add_argument("--total-steps", type=int, required=True)
    parser.add_argument(
        "--save-every-steps",
        type=int,
        help="Save the G and D checkpoints every this many steps. The last step always saves them.",
    )
    parser.add_argument("--batch-size", type=int, default=4, help="Clips per GPU per step.")
    parser.add_argument("--loader-workers", type=int, default=os.getenv("RVC_LOADER_WORKERS"),
                        help="CPU input workers per device. Use zero for in-process loading.")
    parser.add_argument("--prefetch-factor", type=int, default=os.getenv("RVC_PREFETCH_FACTOR"),
                        help="Batches queued per CPU worker (4 for single-chip TPU, 2 for multi-chip).")
    parser.add_argument("--training-cache", action=argparse.BooleanOptionalAction, default=None,
                        help="Share length and path metadata across workers (default on TPU).")
    parser.add_argument(
        "--training-cache-validate",
        action=argparse.BooleanOptionalAction,
        default=os.getenv("RVC_TRAINING_CACHE_VALIDATE", "1") != "0",
        help="Stat source files on startup to invalidate an existing training cache. Disable for static large datasets.",
    )
    parser.add_argument(
        "--tpu-device-checks", action=argparse.BooleanOptionalAction,
        default=os.getenv("RVC_TPU_DEVICE_CHECKS") == "1",
        help="Experimental TPU AdamW with on-device nonfinite checks. Compare throughput before enabling.",
    )
    parser.add_argument(
        "--gpus",
        default="0",
        help="Training device(s): CUDA indices joined by - (e.g. 0 or 0-1), 'tpu', 'tpu:0', 'cpu', or '-'.",
    )
    parser.add_argument(
        "--ddp-reduce-dtype",
        choices=("auto", "fp32", "bf16", "fp16"),
        default="auto",
        help=(
            "Gradient communication precision. Auto uses BF16 on Ampere+ NCCL GPUs for mixed-precision "
            "training, safe pre-divided FP16 on older CUDA GPUs under FP16 training, and FP32 otherwise."
        ),
    )
    parser.add_argument(
        "--ddp-bucket-cap-mb",
        type=int,
        default=DEFAULT_DDP_BUCKET_CAP_MB,
        help="DDP gradient bucket size in MB. Larger buckets reduce PCIe launch overhead.",
    )
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=1,
        help="Micro-batches to accumulate per optimizer step (skips DDP sync on intermediate micro-batches).",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help=f"Time a fresh run after {BENCHMARK_WARMUP} warmup steps. Skip resume, logging and checkpoint writes.",
    )
    parser.add_argument("--pretrained-g", default="")
    parser.add_argument("--pretrained-d", default="")
    parser.add_argument(
        "--default-pretrained",
        action="store_true",
        help="Use the project's default pretrained weights for a fresh run.",
    )
    parser.add_argument("--vocoder", choices=VOCODERS, default="HiFi-GAN")
    parser.add_argument("--version", choices=("v1", "v2"), default="v2")
    parser.add_argument(
        "--v3-discriminator",
        action="store_true",
        help="Use the v3 discriminator (DiscriminatorS + 5 period + 3 multi-resolution STFT discriminators).",
    )
    parser.add_argument(
        "--multiscale-mel-loss",
        action="store_true",
        help="Use multi-scale mel spectrogram loss instead of single-scale mel L1 loss.",
    )
    parser.add_argument("--save-only-latest", action="store_true")
    parser.add_argument(
        "--save-every-weights",
        action="store_true",
        help="Save an inference model with every G and D checkpoint. The last step always saves one.",
    )
    parser.add_argument("--cache-data-in-gpu", action="store_true")
    parser.add_argument("--cleanup", action="store_true")
    parser.add_argument(
        "--reset-optimizer",
        action="store_true",
        help="When resuming from G_*.pth and D_*.pth, start the optimizers without their saved moments. The learning rate schedule continues.",
    )
    parser.add_argument("--checkpointing", action="store_true")
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=DEFAULT_WARMUP_STEPS,
        help="Ramp the learning rate up linearly over this many steps (0 disables warmup).",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Override the config's starting learning rate (e.g. 2e-4).",
    )
    parser.add_argument(
        "--d-lr-ratio",
        type=float,
        default=None,
        help="Discriminator learning rate multiplier relative to the generator (default: 1.0).",
    )
    parser.add_argument(
        "--grad-clip-norm",
        type=float,
        default=DEFAULT_GRAD_CLIP_NORM,
        help="Clip generator and discriminator global gradient norms to this threshold (0 disables clipping).",
    )
    parser.add_argument(
        "--lr-decay-steps",
        type=int,
        default=0,
        help="Apply lr_decay every this many steps instead of once per epoch (0).",
    )
    parser.add_argument(
        "--lr-schedule",
        choices=LR_SCHEDULES,
        default="exponential",
        help="exponential applies lr_decay every epoch or every --lr-decay-steps; cosine decays to --lr-final-ratio at --total-steps.",
    )
    parser.add_argument(
        "--lr-final-ratio",
        type=float,
        default=0.1,
        help="Fraction of the starting learning rate that the cosine schedule reaches at the last step.",
    )
    parser.add_argument(
        "--max-batch-seconds",
        type=float,
        default=0.0,
        help="Limit clips per batch times the longest clip to this much audio (0 disables it).",
    )
    parser.add_argument(
        "--ema-decay",
        type=float,
        default=0.0,
        help="Export inference models from an EMA of the generator weights with this decay (0 disables it).",
    )
    add_performance_arguments(parser)
    args = parser.parse_args(argv)
    if args.loader_workers is not None and args.loader_workers < 0:
        parser.error("--loader-workers must be nonnegative.")
    if args.prefetch_factor is not None and args.prefetch_factor < 1:
        parser.error("--prefetch-factor must be positive.")

    if args.cuda_graphs and args.torch_compile == "off":
        parser.error("--cuda-graphs requires --torch-compile decoder, discriminator or both.")
    if not 0 <= args.pad_to_frames <= 900:
        parser.error("--pad-to-frames must be between 0 and 900.")
    if args.benchmark and args.cleanup:
        parser.error("--benchmark cannot be combined with --cleanup.")
    try:
        args.device_spec_type, args.gpu_ids = parse_training_device_spec(args.gpus)
    except ValueError as error:
        parser.error(str(error))
    if (
        args.benchmark
        and args.device_spec_type == "cuda_or_auto"
        and len(args.gpu_ids) > 1
        and not torch.cuda.is_available()
    ):
        parser.error("A multi-GPU benchmark requires CUDA.")
    if args.save_every_steps is None:
        if not args.benchmark:
            parser.error("--save-every-steps is required for training.")
        args.save_every_steps = args.total_steps
    if args.default_pretrained and (args.pretrained_g or args.pretrained_d):
        parser.error("Choose either --default-pretrained or explicit pretrained paths.")
    for name in (
        "total_steps",
        "save_every_steps",
        "batch_size",
        "ddp_bucket_cap_mb",
        "grad_accum_steps",
    ):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be at least 1.")
    for name in ("warmup_steps", "lr_decay_steps", "max_batch_seconds", "grad_clip_norm"):
        if not getattr(args, name) >= 0:
            parser.error(f"--{name.replace('_', '-')} cannot be negative.")
    if args.learning_rate is not None and not args.learning_rate > 0:
        parser.error("--learning-rate must be above 0.")
    if args.d_lr_ratio is not None and not args.d_lr_ratio > 0:
        parser.error("--d-lr-ratio must be above 0.")
    if not 0 <= args.ema_decay < 1:
        parser.error("--ema-decay must be at least 0 and below 1.")
    if not 0 < args.lr_final_ratio <= 1:
        parser.error("--lr-final-ratio must be above 0 and at most 1.")
    if args.version == "v1" and (args.sample_rate != 40000 or args.vocoder != "HiFi-GAN"):
        parser.error("RVC v1 training requires HiFi-GAN at 40000 Hz.")

    args.experiment_dir = os.path.join(now_dir, "logs", args.model_name)
    # Defer CUDA device property queries into worker processes so the parent
    # never initializes an idle CUDA context on GPU 0 before mp.spawn.
    args.configured_precision = configured_precision(default=None)
    args.train_dtype = torch.float32
    args.export_dtype = torch.float32
    args.reduce_dtype = torch.float32
    args.disc_version = "v3" if args.v3_discriminator else args.version
    return args


def available_cpu_count():
    """Return usable CPU cores, respecting Linux affinity masks and Docker cgroup quotas."""
    limits = [os.cpu_count() or 1]
    if hasattr(os, "sched_getaffinity"):
        try:
            affinity = len(os.sched_getaffinity(0))
            if affinity > 0:
                limits.append(affinity)
        except OSError:
            pass
    try:
        with open("/sys/fs/cgroup/cpu.max", "r", encoding="utf-8") as f:
            parts = f.read().strip().split()
            if len(parts) == 2 and parts[0] != "max":
                quota, period = int(parts[0]), int(parts[1])
                if quota > 0 and period > 0:
                    limits.append(max(1, math.ceil(quota / period)))
    except (OSError, ValueError):
        pass
    try:
        with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "r", encoding="utf-8") as f:
            quota = int(f.read().strip())
        with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us", "r", encoding="utf-8") as f:
            period = int(f.read().strip())
        if quota > 0 and period > 0:
            limits.append(max(1, math.ceil(quota / period)))
    except (OSError, ValueError):
        pass
    return max(1, min(limits))


def parse_gpu_ids(gpus):
    parts = [item.strip() for item in str(gpus).split("-")]
    if not parts or any(not part for part in parts):
        raise ValueError("--gpus must list non-negative CUDA device indices separated by -.")
    try:
        device_ids = [int(part) for part in parts]
    except ValueError as error:
        raise ValueError(
            "--gpus must list non-negative CUDA device indices separated by -."
        ) from error
    if len(set(device_ids)) != len(device_ids) or any(index < 0 for index in device_ids):
        raise ValueError("--gpus must list distinct, non-negative CUDA device indices.")
    return device_ids


def parse_training_device_spec(gpus):
    raw = str(gpus).strip()
    lower = raw.lower()
    if lower in ("", "-"):
        return "auto", [0]
    if lower == "cpu":
        return "cpu", [0]
    if lower == "tpu":
        return "tpu", [None]
    if lower.startswith("tpu:"):
        parts = [item.strip() for item in lower.split("-")]
        if len(parts) > 1:
            raise ValueError(
                "Multi-chip TPU training uses torchrun with `python -m torch.tpu.distributed` and `--gpus tpu`."
            )
        suffix = parts[0].split(":", 1)[1].strip()
        try:
            index = int(suffix)
        except ValueError as error:
            raise ValueError(
                "--gpus TPU syntax must be 'tpu' or 'tpu:<non-negative-index>'."
            ) from error
        if index < 0:
            raise ValueError(
                "--gpus TPU index must be a non-negative integer."
            )
        return "tpu", [index]
    return "cuda_or_auto", parse_gpu_ids(raw)


def resolve_training_devices(gpus):
    spec_type, spec_ids = parse_training_device_spec(gpus)
    if spec_type == "cpu":
        return "cpu", [0]
    if spec_type == "tpu":
        if not tpu_available():
            raise RuntimeError(
                f"TPU was requested for training, but no TorchTPU device is available.\n{TPU_INSTALL_HINT}"
            )
        return "tpu", list(spec_ids)
    if spec_type == "auto":
        if torch.cuda.is_available():
            return "cuda", [0]
        if tpu_available():
            return "tpu", [None]
        if torch.backends.mps.is_available():
            return "mps", [0]
        return "cpu", [0]
    if torch.cuda.is_available():
        device_count = torch.cuda.device_count()
        if any(index >= device_count for index in spec_ids):
            raise ValueError("--gpus must list distinct, available CUDA devices.")
        return "cuda", list(spec_ids)
    if tpu_available():
        if len(spec_ids) > 1:
            raise ValueError(
                "Multi-chip TPU training uses torchrun with `python -m torch.tpu.distributed` and `--gpus tpu`."
            )
        return "tpu", [None]
    if torch.backends.mps.is_available():
        return "mps", [0]
    return "cpu", [0]


def configured_precision(default="fp32"):
    try:
        with open(
            os.path.join(now_dir, "assets", "config.json"), "r", encoding="utf-8"
        ) as f:
            return json.load(f)["precision"]
    except (FileNotFoundError, json.JSONDecodeError, KeyError):
        return default


def resolve_train_dtype(
    precision, cuda_available, bf16_supported, device_names=(), device_type=None
):
    if device_type == "tpu":
        if precision in (None, "", "bf16", "fp16") and bf16_supported:
            train_dtype = torch.bfloat16
        else:
            train_dtype = torch.float32
        export_dtype = torch.float32 if train_dtype == torch.float32 else torch.float16
        return train_dtype, export_dtype, []
    precision = precision or "fp32"
    if precision == "bf16" and cuda_available and bf16_supported:
        train_dtype = torch.bfloat16
    elif precision == "fp16" and cuda_available:
        train_dtype = torch.float16
    else:
        train_dtype = torch.float32
    export_dtype = torch.float32 if train_dtype == torch.float32 else torch.float16
    unreliable = []
    if train_dtype == torch.float16:
        unreliable = [
            name for name in device_names if "GTX16" in name.upper().replace(" ", "")
        ]
        if unreliable:
            train_dtype = torch.float32
    return train_dtype, export_dtype, unreliable


def configured_train_dtype():
    precision = configured_precision(default=None)
    cuda_available = torch.cuda.is_available()
    if not cuda_available and tpu_available():
        train_dtype, _, _ = resolve_train_dtype(
            precision, False, tpu_bf16_supported(), device_type="tpu"
        )
        return train_dtype
    bf16_supported = cuda_available and torch.cuda.is_bf16_supported()
    train_dtype, _, _ = resolve_train_dtype(precision, cuda_available, bf16_supported)
    return train_dtype


def fp16_unreliable_gpus(gpus):
    names = [torch.cuda.get_device_name(index) for index in parse_gpu_ids(gpus)]
    return [name for name in names if "GTX16" in name.upper().replace(" ", "")]


def load_experiment_config(args):
    config_save_path = os.path.join(args.experiment_dir, "config.json")
    try:
        with open(config_save_path, "r", encoding="utf-8") as f:
            config = HParams(**json.load(f))
    except FileNotFoundError:
        print(
            f"Config file not found at {config_save_path}. Did you run preprocessing and feature extraction steps?"
        )
        sys.exit(1)

    config.data.training_files = os.path.join(args.experiment_dir, "filelist.txt")
    expected_feature_dim = 256 if args.version == "v1" else 768
    configured_feature_dim = int(getattr(config.model, "text_enc_hidden_dim", 768))
    if configured_feature_dim != expected_feature_dim:
        raise ValueError(
            f"RVC {args.version} training requires {expected_feature_dim}-channel features, "
            f"but the experiment config uses {configured_feature_dim}."
        )
    return config


def read_model_info(args):
    try:
        with open(
            os.path.join(args.experiment_dir, "model_info.json"), "r", encoding="utf-8"
        ) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def check_dataset_sample_rate(args, config):
    dataset_format = str(read_model_info(args).get("dataset_format", "wav")).lower()
    if dataset_format not in {"wav", "flac"}:
        dataset_format = "wav"
    try:
        with os.scandir(os.path.join(args.experiment_dir, "sliced_audios")) as files:
            wav = next((f.path for f in files if f.name.endswith(f".{dataset_format}")), None)
    except FileNotFoundError:
        wav = None
    if not wav:
        print(f"No {dataset_format} file found.")
        return
    import soundfile as sf
    sr = sf.info(wav).samplerate
    if sr != config.data.sample_rate:
        print(
            f"Error: Pretrained model sample rate ({config.data.sample_rate} Hz) does not match dataset audio sample rate ({sr} Hz)."
        )
        sys.exit(1)


_CLEANUP_SKIP_DIRS = frozenset({
    "extracted",
    "f0",
    "f0_voiced",
    "sliced_audios_16k",
    ".training-cache",
    ".training-shards",
    ".dataset-archives",
})


def remove_previous_attempt(experiment_dir):
    for root, dirs, files in os.walk(experiment_dir, topdown=True):
        dirs[:] = [d for d in dirs if d not in _CLEANUP_SKIP_DIRS]
        for name in files:
            file_name, file_extension = os.path.splitext(name)
            if (
                file_extension in (".0", ".pth")
                or name.endswith((".spec.pt", ".pth.tmp"))
                or (file_name.startswith("added") and file_extension == ".index")
            ):
                os.remove(os.path.join(root, name))
        if "eval" in dirs:
            folder_path = os.path.join(root, "eval")
            for item in os.listdir(folder_path):
                item_path = os.path.join(folder_path, item)
                if os.path.isfile(item_path):
                    os.remove(item_path)
            os.rmdir(folder_path)
            dirs.remove("eval")


def cpu_allreduce_hook(group, bucket):
    buffer = bucket.buffer()
    work = dist.all_reduce(buffer.cpu(), group=group, async_op=True)
    world_size = dist.get_world_size(group)

    def unstage(future):
        return buffer.copy_(future.value()[0].div_(world_size))

    return work.get_future().then(unstage)


def make_compress_hook(dtype):
    """Compress DDP gradient buckets to BF16/FP16 after dividing in FP32 to prevent overflow."""

    def hook(group, bucket):
        group_to_use = group if group is not None else dist.group.WORLD
        world_size = dist.get_world_size(group_to_use)
        buffer = bucket.buffer()
        buffer.div_(world_size)
        compressed = buffer.to(dtype)
        work = dist.all_reduce(compressed, group=group_to_use, async_op=True)

        def decompress(future):
            return buffer.copy_(future.value()[0])

        return work.get_future().then(decompress)

    return hook


def ddp_reduce_dtype(args, device_ids, capabilities=None, device_type="cuda"):
    # Decide identically on every rank so all ranks execute matching collectives,
    # even when the selected GPUs have different compute capabilities.
    if len(device_ids) == 1 or args.ddp_reduce_dtype == "fp32":
        return torch.float32
    if args.ddp_reduce_dtype == "auto" and args.train_dtype == torch.float32:
        return torch.float32
    if device_type == "tpu":
        if args.ddp_reduce_dtype == "fp16":
            raise ValueError(
                "FP16 gradient communication is not supported on TPU; use auto, bf16, or fp32."
            )
        if args.ddp_reduce_dtype == "bf16" or args.train_dtype == torch.bfloat16:
            return torch.bfloat16
        return torch.float32
    nccl_ready = sys.platform != "win32" and dist.is_nccl_available()
    if args.ddp_reduce_dtype == "fp16":
        if nccl_ready:
            return torch.float16
        raise ValueError("FP16 gradient communication requires Linux CUDA with NCCL.")
    bf16_capable = False
    if nccl_ready and torch.cuda.nccl.version() >= (2, 10):
        if capabilities is None:
            capabilities = [torch.cuda.get_device_capability(i) for i in device_ids]
        bf16_capable = all(cap[0] >= 8 for cap in capabilities)
    if args.ddp_reduce_dtype == "bf16":
        if bf16_capable:
            return torch.bfloat16
        raise ValueError(
            "BF16 gradient communication requires NCCL 2.10+ and BF16-capable GPUs."
        )
    if bf16_capable:
        return torch.bfloat16
    if nccl_ready and args.train_dtype == torch.float16:
        return torch.float16
    return torch.float32


def build_optimizer_param_groups(model, weight_decay=DEFAULT_WEIGHT_DECAY):
    """Keep the old checkpoint layout but apply RVC's AdamW decay to all parameters."""
    embedding_ids = {
        id(module.weight)
        for module in model.modules()
        if isinstance(module, torch.nn.Embedding)
    }
    kernels, other = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if (
            id(param) in embedding_ids
            or param.ndim <= 1
            or name.endswith(
                (
                    ".bias",
                    ".parametrizations.weight.original",
                    ".original1",
                    ".weight_v",
                    ".weight_orig",
                )
            )
        ):
            other.append(param)
        else:
            kernels.append(param)
    return [
        {"params": params, "weight_decay": weight_decay}
        for params in (kernels, other)
        if params
    ]


def discriminator_s_uses_spectral_norm(checkpoint_path, default=False):
    """Inspect a discriminator checkpoint to match DiscriminatorS's normalization; default False (weight_norm) for fresh runs."""
    if not checkpoint_path or checkpoint_path in ("", "None"):
        return default
    try:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else {}
    except Exception:
        return default
    if any(
        key.startswith("discriminators.0.")
        and (
            key.endswith((".parametrizations.weight.original", ".weight_orig"))
            or key.endswith(("._u", "._v", ".weight_u", ".weight_v_sn"))
        )
        for key in state
    ):
        return True
    if any(
        key.startswith("discriminators.0.")
        and key.endswith((".weight_g", ".weight_v", ".original0", ".original1"))
        for key in state
    ):
        return False
    return default


def discriminator_checkpoint_version(checkpoint_path):
    """Return 'v1', 'v2', or 'v3' for a discriminator checkpoint, or None if unrecognized."""
    if not checkpoint_path or checkpoint_path in ("", "None"):
        return None
    try:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else None
    except Exception:
        return None
    if not isinstance(state, dict):
        return None
    indices = set()
    disc6_conv0_w = None
    for key, val in state.items():
        if not key.startswith("discriminators."):
            continue
        parts = key.split(".")
        if len(parts) < 3 or not parts[1].isdigit():
            continue
        idx = int(parts[1])
        indices.add(idx)
        if (
            idx == 6
            and parts[2] == "convs"
            and len(parts) >= 4
            and parts[3] == "0"
            and key.endswith((".weight", ".weight_v", ".parametrizations.weight.original1"))
        ):
            disc6_conv0_w = val
    if disc6_conv0_w is not None and disc6_conv0_w.ndim == 4 and disc6_conv0_w.shape[-1] == 9:
        return "v3"
    if len(indices) == 7:
        return "v1"
    if len(indices) == 9:
        return "v2"
    return None


def wrap_ddp(
    model,
    device,
    reduce_dtype,
    bucket_cap_mb=DEFAULT_DDP_BUCKET_CAP_MB,
    static_graph=False,
):
    options = {
        "gradient_as_bucket_view": True,
        "bucket_cap_mb": bucket_cap_mb,
    }
    if static_graph:
        options["static_graph"] = True
    # Cloud images can ship older PyTorch builds than requirements.txt.
    if "batched_grad_copy" in inspect.signature(DDP).parameters:
        options["batched_grad_copy"] = True
    if device.type == "cuda":
        options["device_ids"] = [device.index]
    model = DDP(model, **options)
    if device.type in ("cuda", "tpu") and dist.get_backend() == "gloo":
        model.register_comm_hook(None, cpu_allreduce_hook)
    elif reduce_dtype in (torch.bfloat16, torch.float16):
        model.register_comm_hook(None, make_compress_hook(reduce_dtype))
    return model


def latest_checkpoint_pair(experiment_dir):
    generators = sorted(
        glob.glob(os.path.join(experiment_dir, "G_*.pth")),
        key=os.path.getmtime,
        reverse=True,
    )
    for generator in generators:
        discriminator = os.path.join(
            experiment_dir, "D_" + os.path.basename(generator)[2:]
        )
        if os.path.isfile(discriminator):
            return generator, discriminator
    if generators:
        return generators[0], None
    discriminators = glob.glob(os.path.join(experiment_dir, "D_*.pth"))
    return None, discriminators[0] if discriminators else None


def main():
    args = parse_arguments()
    config = load_experiment_config(args)
    check_dataset_sample_rate(args, config)

    device_type, device_ids = resolve_training_devices(args.gpus)
    use_torchrun = device_type == "tpu" and torchrun_active()
    linux_cuda = sys.platform.startswith("linux") and device_type == "cuda"
    linux_tpu = sys.platform.startswith("linux") and device_type == "tpu"
    if args.torch_compile != "off" and not (linux_cuda or linux_tpu):
        raise ValueError("Selective torch.compile requires Linux CUDA or Linux TPU training.")
    if args.cuda_graphs and not linux_cuda:
        raise ValueError("--cuda-graphs requires Linux CUDA training.")
    world_size = int(os.environ["WORLD_SIZE"]) if use_torchrun else len(device_ids)
    if args.ddp_autotune or args.nccl_diagnostics:
        if not (linux_cuda and world_size > 1 and dist.is_nccl_available()):
            raise ValueError("DDP autotuning and NCCL diagnostics require multiple Linux CUDA GPUs with NCCL.")
    if args.nccl_diagnostics:
        enable_nccl_diagnostics()

    if args.default_pretrained and (
        args.benchmark or args.cleanup or not any(latest_checkpoint_pair(args.experiment_dir))
    ):
        from shared.tools.pretrained_selector import pretrained_selector

        args.pretrained_g, args.pretrained_d = pretrained_selector(
            args.vocoder, args.sample_rate, args.version
        )
        default_d_version = discriminator_checkpoint_version(args.pretrained_d)
        if default_d_version is not None and default_d_version != args.disc_version:
            if not use_torchrun or int(os.environ.get("RANK", "0")) == 0:
                print(
                    f"Skipping default pretrained discriminator {os.path.basename(args.pretrained_d)} "
                    f"({default_d_version}) because {args.disc_version} discriminator is selected; "
                    "initializing discriminator from scratch."
                )
            args.pretrained_d = ""

    if use_torchrun:
        rank = int(os.environ["RANK"])
        tpu_ids = [None] * world_size
        run(
            rank,
            world_size,
            args,
            config,
            device_type,
            tpu_ids,
            cleanup_on_rank0=args.cleanup,
        )
        return

    if world_size > 1:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        # Avoid multi-process OpenMP/BLAS thread oversubscription under mp.spawn.
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ.setdefault(var, "1")
    if args.ddp_autotune:
        args.ddp_bucket_cap_mb = tune_bucket_size(
            args, lambda trial: launch_workers(trial, config, device_type, device_ids)
        )
    if args.cleanup:
        remove_previous_attempt(args.experiment_dir)
    launch_workers(args, config, device_type, device_ids)


def launch_workers(args, config, device_type, device_ids):
    world_size = len(device_ids)
    if world_size == 1:
        run(0, 1, args, config, device_type, device_ids)
        return
    os.environ["MASTER_PORT"] = str(randint(20000, 55555))
    # Only rank zero writes the score, and the parent reads it after join.
    score = mp.get_context("spawn").RawValue("d", 0) if args.benchmark else None
    mp.spawn(
        run,
        args=(world_size, args, config, device_type, device_ids, score),
        nprocs=world_size,
        join=True,
    )
    if score is not None:
        if score.value <= 0:
            raise RuntimeError("DDP benchmark returned no throughput measurement.")
        return score.value


def resolve_worker_precision(rank, world_size, args, device_type, device_ids):
    if device_type == "tpu":
        bf16_ok = tpu_bf16_supported()
        args.train_dtype, args.export_dtype, _ = resolve_train_dtype(
            args.configured_precision,
            cuda_available=False,
            bf16_supported=bf16_ok,
            device_type="tpu",
        )
        if args.configured_precision == "fp16" and rank == 0:
            if args.train_dtype == torch.bfloat16:
                print(
                    "FP16 is not native on TPU; training with BF16 mixed precision."
                )
            else:
                print("FP16 is not supported on TPU; training in FP32.")
        args.reduce_dtype = ddp_reduce_dtype(
            args, device_ids, device_type="tpu"
        )
        return
    if device_type != "cuda":
        args.train_dtype = torch.float32
        args.export_dtype = torch.float32
        args.reduce_dtype = torch.float32
        return
    device_id = device_ids[rank]
    local_info = (
        torch.cuda.get_device_name(device_id),
        torch.cuda.get_device_capability(device_id),
        bool(torch.cuda.is_bf16_supported()),
    )
    if world_size > 1:
        gathered = [None] * world_size
        dist.all_gather_object(gathered, local_info)
    else:
        gathered = [local_info]
    names = [info[0] for info in gathered]
    if (
        rank == 0
        and world_size > 1
        and dist.get_backend() == "nccl"
        and getattr(args, "nccl_diagnostics", False)
    ):
        report_nccl_peers(device_ids, names)
    capabilities = [info[1] for info in gathered]
    bf16_supported = all(info[2] for info in gathered)
    args.train_dtype, args.export_dtype, unreliable = resolve_train_dtype(
        args.configured_precision,
        cuda_available=True,
        bf16_supported=bf16_supported,
        device_names=names,
    )
    if unreliable and rank == 0:
        print(
            f"FP16 training is unreliable on {', '.join(unreliable)}, so this run trains in FP32."
        )
    args.reduce_dtype = ddp_reduce_dtype(args, device_ids, capabilities=capabilities)


def run(
    rank,
    world_size,
    args,
    config,
    device_type,
    device_ids,
    score=None,
    cleanup_on_rank0=False,
):
    faulthandler.enable()
    if world_size > 1:
        threads = (
            1
            if device_type in ("cuda", "tpu")
            else max(1, available_cpu_count() // world_size)
        )
        torch.set_num_threads(threads)
    device_id = device_ids[rank]
    if device_type == "cuda":
        torch.cuda.set_device(device_id)
        device = torch.device("cuda", device_id)
        configure_cuda(args)
        # Probe ZLUDA only on the assigned GPU, never in DataLoader workers.
        import shared.zluda
    elif device_type == "tpu":
        require_tpu()
        device = tpu_device(device_id)
        # Prevent spawned CPU DataLoader workers from loading TorchTPU/PJRT.
        disable_tpu_child_autoload()
    else:
        device = torch.device(device_type)
    if world_size > 1:
        if device_type == "tpu":
            backend = tpu_distributed_backend()
        elif sys.platform == "win32" or device_type != "cuda":
            backend = "gloo"
        else:
            backend = "nccl"
        pg_kwargs = {}
        if (
            backend == "nccl"
            and device_type == "cuda"
            and "device_id" in inspect.signature(dist.init_process_group).parameters
        ):
            pg_kwargs["device_id"] = device
        dist.init_process_group(
            backend=backend,
            init_method="env://",
            world_size=world_size,
            rank=rank,
            **pg_kwargs,
        )
    try:
        if cleanup_on_rank0:
            if rank == 0:
                remove_previous_attempt(args.experiment_dir)
            if world_size > 1:
                dist.barrier()
        resolve_worker_precision(rank, world_size, args, device_type, device_ids)
        torch.manual_seed(config.train.seed + rank)
        rate = Trainer(rank, world_size, args, config, device).fit()
        if rank == 0 and score is not None:
            score.value = rate
    finally:
        if world_size > 1:
            dist.destroy_process_group()


class Trainer:
    def __init__(self, rank, world_size, args, config, device):
        self.rank = rank
        self.world_size = world_size
        self.args = args
        self.config = config
        self.device = device
        self.segment_frames = config.train.segment_size // config.data.hop_length
        self.log_interval = int(config.train.log_interval)
        if self.log_interval < 1:
            raise ValueError("train.log_interval must be at least 1")
        self.use_amp = device.type in ("cuda", "tpu") and args.train_dtype in (
            torch.bfloat16,
            torch.float16,
        )
        self.cache_in_gpu = device.type == "cuda" and getattr(args, "cache_data_in_gpu", False)
        self.pad_to_frames = int(getattr(args, "pad_to_frames", 0)) or (
            DEFAULT_TPU_PAD_TO_FRAMES if device.type == "tpu" else 0
        )
        self.grad_accum_steps = max(1, int(getattr(args, "grad_accum_steps", 1)))
        self.cuda_graphs = device.type == "cuda" and getattr(args, "cuda_graphs", False)
        self.decoder_cuda_graphs = (
            self.cuda_graphs
            and self.grad_accum_steps == 1
            and getattr(args, "torch_compile", "off") in ("decoder", "both")
        )
        self.workers = getattr(args, "loader_workers", None)
        if self.workers is None:
            self.workers = max(1, min(4, available_cpu_count() // world_size))
        queue_depth = 4 if device.type == "tpu" else 8
        self.prefetch = getattr(args, "prefetch_factor", None) or max(2, queue_depth // world_size)
        self.defer_spec = False
        self.input_stream = None
        self.pending_rng = None
        self._micro_batches = []
        self.global_step = 0
        self.loss_sums = torch.zeros(6, device=device, dtype=torch.float32)
        self.batch_count = 0
        self.cache = None
        self.dataset = None
        self.loader = None
        self.last_batch = None
        self.writer = None
        self.exporter = None
        self.ema = None
        self.lr_schedule = None
        self.progress = None
        self.epoch = 0
        self.epoch_step = 0
        self.logged_losses = None
        self._skipped_steps = {"D": 0, "G": 0}
        self.device_checks = device.type == "tpu" and getattr(args, "tpu_device_checks", False)
        self.device_skips = {}

    def _apply_lr_overrides(self):
        if self.args.learning_rate is not None:
            new_g_initial = self.args.learning_rate * g_lr_coeff
            for group in self.optim_g.param_groups:
                old_initial = group["initial_lr"]
                scale = new_g_initial / old_initial if old_initial > 0 else 1.0
                group["initial_lr"] = new_g_initial
                group["lr"] = group["lr"] * scale
            if self.args.d_lr_ratio is None:
                new_d_initial = self.args.learning_rate * d_lr_coeff
                for group in self.optim_d.param_groups:
                    old_initial = group["initial_lr"]
                    scale = new_d_initial / old_initial if old_initial > 0 else 1.0
                    group["initial_lr"] = new_d_initial
                    group["lr"] = group["lr"] * scale
        if self.args.d_lr_ratio is not None:
            g_initial = self.optim_g.param_groups[0]["initial_lr"]
            new_d_initial = g_initial * self.args.d_lr_ratio
            for group in self.optim_d.param_groups:
                old_initial = group["initial_lr"]
                scale = new_d_initial / old_initial if old_initial > 0 else 1.0
                group["initial_lr"] = new_d_initial
                group["lr"] = group["lr"] * scale

    def fit(self):
        self.build_data()
        last_g, last_d = None, None
        if not self.args.benchmark:
            last_g, last_d = latest_checkpoint_pair(self.args.experiment_dir)
        self.build_models(last_g, last_d)
        epoch, start_batch, extra = self.restore(last_g, last_d)
        for optimizer in (self.optim_g, self.optim_d):
            for group in optimizer.param_groups:
                group.setdefault("initial_lr", group["lr"])
        if last_g and (
            self.args.learning_rate is not None or self.args.d_lr_ratio is not None
        ):
            self._apply_lr_overrides()
        if self.args.lr_schedule == "cosine":
            self.build_lr_schedule(extra.get("lr_schedule"))
        if self.rank == 0 and self.args.ema_decay > 0:
            self.build_ema(last_g, extra.get("ema"))

        if self.args.benchmark:
            return self.benchmark()

        if self.rank == 0:
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(
                log_dir=os.path.join(self.args.experiment_dir, "eval"),
                purge_step=self.global_step + 1 if self.global_step else 0,
                max_queue=1000,
            )
            self.exporter = AsyncInferenceExporter(self.device)

        if self.rank == 0:
            print(self.summary(epoch, start_batch, last_g))
            max_dup = getattr(self.sampler, "max_bucket_duplication", 1.0)
            if max_dup > 2.0:
                print(
                    f"Warning: at least one length bucket has fewer clips than the global "
                    f"batch size (up to {max_dup:.1f}x clip duplication per batch). "
                    f"Consider lowering --batch-size or using a larger dataset."
                )
        total_steps = self.args.total_steps
        finished = self.global_step >= total_steps
        if finished and self.rank == 0:
            print(
                f"{self.args.model_name} already reached step {total_steps}. "
                "Raise the total steps to continue training."
            )
        self.progress = tqdm(
            total=max(total_steps, self.global_step),
            initial=self.global_step,
            desc="Training",
            unit="step",
            dynamic_ncols=True,
            disable=self.rank != 0 or finished,
        )
        try:
            while self.global_step < total_steps:
                self.train_epoch(epoch, start_batch)
                epoch, start_batch = epoch + 1, 0
        finally:
            self.progress.close()
            if self.exporter is not None:
                self.exporter.close()
            if self.writer is not None:
                self.writer.close()
        if self.rank == 0 and not finished:
            print(
                f"{self.args.model_name} | training completed at epoch {self.epoch}, step {self.global_step}"
            )

    def benchmark(self):
        """Measure completed training work, including input loading, across all ranks."""

        def timestamp():
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            elif self.device.type == "tpu":
                tpu_sync()
            if self.world_size > 1:
                dist.barrier()
            return time.perf_counter()

        warmup = BENCHMARK_WARMUP
        steps = self.args.total_steps
        if self.device.type == "tpu":
            self.benchmark_losses = torch.zeros(2, device=self.device)
        if self.rank == 0:
            print(self.summary(1, 0, None), flush=True)
        clips = 0
        epoch = 1
        micro = 0
        start = None
        while True:
            self.sampler.set_epoch(epoch)
            for index, (batch, frame_count_cpu) in enumerate(self.batches()):
                if micro == 0:
                    self.set_learning_rate(epoch)
                    micro_target = min(self.grad_accum_steps, len(self.sampler) - index)
                if self.grad_accum_steps == 1:
                    self.train_step(batch, frame_count_cpu=frame_count_cpu)
                    stepped = True
                else:
                    stepped = self.train_micro_step(
                        batch,
                        micro,
                        micro_target,
                        frame_count_cpu=frame_count_cpu,
                    )
                    micro = 0 if stepped else micro + 1
                if start is not None:
                    clips += batch[0].size(0) * self.world_size
                if stepped and self.global_step == warmup:
                    start = timestamp()
                    if self.rank == 0 and self.device.type == "tpu":
                        print(f"Warmup complete. Timing {steps} optimizer steps.", flush=True)
                if stepped and self.global_step == warmup + steps:
                    elapsed = timestamp() - start
                    if self.device.type == "tpu":
                        # Read only after synchronization, outside the timed loop.
                        means = self.check_benchmark_updates()
                        if self.rank == 0:
                            print(f"Mean losses including warmup | G {means[0]:.4f} | D {means[1]:.4f} | no skipped updates")
                    if self.rank == 0:
                        print(
                            f"Benchmark | {clips} clips in {elapsed:.2f} s | "
                            f"{clips / elapsed:.2f} clips/s | {steps / elapsed:.2f} steps/s"
                        )
                    return clips / elapsed
            epoch += 1

    def check_benchmark_updates(self):
        means = (self.benchmark_losses / self.global_step).cpu().tolist()
        skips = self._skipped_steps.copy()
        skips.update((key, int(count.item())) for key, count in self.device_skips.items())
        if any(skips.values()) or not all(map(math.isfinite, means)):
            raise RuntimeError(f"Unstable TPU benchmark. Mean G/D losses {means}, skipped {skips}")
        return means

    def summary(self, epoch, start_batch, last_g):
        args, data = self.args, self.config.data
        precision = (
            {torch.float16: "FP16", torch.bfloat16: "BF16"}[args.train_dtype]
            if self.use_amp
            else "FP32"
        )
        if self.device.type == "cuda":
            device = f"GPU {args.gpus}"
        elif self.device.type == "tpu":
            device = f"TPU x{self.world_size}" if self.world_size > 1 else "TPU"
        else:
            device = self.device.type.upper()
        speaker_rows = self.config.model.spk_embed_dim
        speakers = len(self.dataset.speaker_ids) if self.dataset is not None else speaker_rows
        speaker_summary = f"{speakers} speaker{'' if speakers == 1 else 's'}"
        if speakers != speaker_rows:
            speaker_summary += f" ({speaker_rows} embedding rows)"
        steps_per_epoch = math.ceil(len(self.sampler) / self.grad_accum_steps)
        parts = [
            args.model_name,
            f"{args.vocoder} {data.sample_rate} Hz {args.version}",
            speaker_summary,
            f"{device} {precision}",
            f"batch {args.batch_size} per device, {steps_per_epoch} steps per epoch",
        ]
        if self.world_size > 1:
            reduction = {
                torch.bfloat16: "BF16",
                torch.float16: "FP16",
            }.get(args.reduce_dtype, "FP32")
            parts.append(
                f"DDP {dist.get_backend()} {reduction} gradients ({args.ddp_bucket_cap_mb} MB buckets), "
                f"up to {args.batch_size * self.world_size * self.grad_accum_steps} clips/step"
            )
        if self.grad_accum_steps > 1:
            parts.append(f"grad accum x{self.grad_accum_steps}")
        if args.benchmark:
            parts.append(f"{BENCHMARK_WARMUP} warmup + {args.total_steps} timed steps, no saves")
        else:
            epochs = math.ceil(args.total_steps / steps_per_epoch)
            parts.append(f"{args.total_steps} total steps (~{epochs} epochs)")
            parts.append(f"saving every {args.save_every_steps} steps")
        options = []
        if args.v3_discriminator:
            options.append("v3 discriminator")
        if args.multiscale_mel_loss:
            options.append("multiscale mel loss")
        if args.torch_compile != "off":
            backend_suffix = " (tpu)" if self.device.type == "tpu" else ""
            options.append(f"torch.compile {args.torch_compile}{backend_suffix}")
        if self.device.type == "tpu":
            options.append(f"TorchTPU {tpu_mode()}")
            if self.device_checks:
                options.append("device-side AdamW checks" + (" (D only)" if args.ema_decay else ""))
        if not self.cache_in_gpu:
            options.append(f"{self.workers} loader workers per device")
            if self.workers:
                options.append(f"prefetch {self.prefetch} batches per worker")
        if self.cuda_graphs:
            options.append("CUDA Graphs requested")
        if self.device.type == "cuda" and args.allow_tf32:
            options.append("TF32 allowed")
        if self.device.type == "cuda" and args.cudnn_benchmark:
            options.append("cuDNN autotuning")
        if self.pad_to_frames:
            options.append(f"padding to multiples of {self.pad_to_frames} frames")
        if args.max_batch_seconds:
            sizes = self.sampler.bucket_batch_sizes
            options.append(
                f"max {args.max_batch_seconds:g} s audio per batch ({min(sizes)}-{max(sizes)} clips)"
            )
        g_lr = self.optim_g.param_groups[0]["initial_lr"]
        d_lr = self.optim_d.param_groups[0]["initial_lr"]
        if math.isclose(g_lr, d_lr):
            options.append(f"lr {g_lr:g}")
        else:
            options.append(f"lr G {g_lr:g} / D {d_lr:g}")
        if args.grad_clip_norm > 0:
            options.append(f"grad clip {args.grad_clip_norm:g}")
        if args.warmup_steps:
            options.append(f"{args.warmup_steps} warmup steps")
        if self.lr_schedule is not None:
            schedule = self.lr_schedule
            end = min(schedule["final_ratio"], schedule["start_factor"])
            options.append(
                f"cosine LR {schedule['start_factor']:.3g}x to {end:.3g}x from step {schedule['start_step']}"
            )
        elif args.lr_decay_steps:
            options.append(f"lr_decay every {args.lr_decay_steps} steps")
        if self.ema is not None:
            options.append(f"generator EMA {args.ema_decay:g}")
        if self.cache_in_gpu:
            options.append("dataset cached in GPU")
        if args.checkpointing:
            options.append("checkpointing")
        if options:
            parts.append(", ".join(options))
        pretrained = [
            os.path.basename(path)
            for path in (args.pretrained_g, args.pretrained_d)
            if path not in ("", "None")
        ]
        if last_g:
            parts.append(
                f"resuming at step {self.global_step}, epoch {epoch} batch {start_batch + 1} of {len(self.sampler)}"
                + (" with a fresh optimizer state" if args.reset_optimizer else "")
            )
        elif pretrained:
            parts.append(f"from {' and '.join(pretrained)}")
        else:
            parts.append("from scratch")
        return " | ".join(parts)

    def update_postfix(self):
        text = f"epoch {self.epoch}"
        if self.logged_losses is not None:
            total, disc, mel = self.logged_losses
            text += f", g {total:.2f}, d {disc:.2f}, mel {mel:.2f}"
        self.progress.set_postfix_str(text, refresh=False)

    def build_data(self):
        from rvc.train.data_utils import (
            DistributedBucketSampler,
            TextAudioCollateMultiNSFsid,
            TextAudioLoaderMultiNSFsid,
        )

        data = self.config.data
        max_frames = int(self.args.max_batch_seconds * data.sample_rate / data.hop_length)
        is_zluda = (
            self.device.type == "cuda"
            and torch.cuda.get_device_name(self.device).endswith("[ZLUDA]")
        )
        self.defer_spec = (
            self.device.type == "cuda"
            and not self.cache_in_gpu
            and not is_zluda
            and (data.filter_length - data.hop_length) % 2 == 0
        )
        cache = None
        use_cache = getattr(self.args, "training_cache", None)
        if use_cache is None:
            use_cache = self.device.type == "tpu"
        if use_cache:
            from rvc.train.training_cache import TrainingCache

            # One process validates/builds the index before the other ranks map it.
            if self.rank == 0:
                validate_cache = getattr(self.args, "training_cache_validate", True)
                cache = TrainingCache(data, validate=validate_cache)
                print("Using packed training shards." if cache.packed else "Using mapped training metadata.")
            if self.world_size > 1:
                dist.barrier()
            if self.rank != 0:
                cache = TrainingCache(data, prepare=False)
        self.dataset = TextAudioLoaderMultiNSFsid(
            data, compute_spec=not self.defer_spec, cache=cache, show_progress=self.rank == 0
        )
        self.collate = TextAudioCollateMultiNSFsid(
            defer_spec=self.defer_spec,
            filter_length=data.filter_length,
            hop_length=data.hop_length,
            pad_to_frames=self.pad_to_frames,
            max_frames=max_frames or None,
            pack_metadata=use_cache and self.device.type != "cuda",
        )
        self.sampler = DistributedBucketSampler(
            self.dataset,
            self.args.batch_size,
            list(BUCKET_BOUNDARIES),
            num_replicas=self.world_size,
            rank=self.rank,
            shuffle=True,
            max_frames=max_frames or None,
        )
        if len(self.sampler) < 3:
            print(
                "Not enough data present in the training set. Perhaps you forgot to slice the audio files in preprocess?"
            )
            sys.exit(1)
        if self.rank == 0:
            included = sum(map(len, self.sampler.buckets))
            steps = math.ceil(len(self.sampler) / self.grad_accum_steps)
            print(f"{included:,} eligible clips, {len(self.dataset)-included:,} outside buckets, "
                  f"{self.sampler.total_size-included:,} padding repeats per epoch.")
            if not self.args.benchmark and self.args.total_steps < steps:
                print(f"Training stops before one full pass. One epoch takes {steps:,} steps.")
        if not self.cache_in_gpu:
            self.input_stream = (
                torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None
            )
            self.loader = DataLoader(
                self.dataset,
                num_workers=self.workers,
                shuffle=False,
                pin_memory=self.device.type == "cuda",
                collate_fn=self.collate,
                batch_sampler=self.sampler,
                persistent_workers=self.workers > 0,
                prefetch_factor=self.prefetch if self.workers else None,
            )

    def build_models(self, last_g, last_d=None):
        from rvc.algorithm.discriminators import MultiPeriodDiscriminator
        from rvc.algorithm.synthesizers import Synthesizer

        config, args = self.config, self.args
        if last_g:
            ckpt = torch.load(last_g, map_location="cpu", weights_only=True)
            spk_dim = ckpt["model"]["emb_g.weight"].shape[0]
            del ckpt
        else:
            spk_dim = int(read_model_info(args).get("speakers_id", config.model.spk_embed_dim))

        # Older file lists can retain holes after filtering. Preserve the ID
        # used by each clip, including when benchmarking a subset of speakers.
        ids = self.dataset.speaker_ids if self.dataset is not None else set()
        if ids and min(ids) < 0:
            raise ValueError(f"Speaker IDs must be nonnegative, found {min(ids)}.")
        required = max(ids, default=-1) + 1
        if required > spk_dim:
            if self.rank == 0:
                print(
                    f"Speaker ID {required - 1} requires {required} embedding rows. "
                    f"Expanding from {spk_dim} without renumbering speakers.",
                    flush=True,
                )
            spk_dim = required
        # Initialize the full reference embedding before the v2 encoder and D
        # so single-speaker experiments consume the same seeded random draws.
        if args.vocoder == "HiFi-GAN" and not last_g:
            config.model.spk_embed_dim = max(config.model.spk_embed_dim, spk_dim)
        else:
            config.model.spk_embed_dim = spk_dim

        net_g = Synthesizer(
            config.data.filter_length // 2 + 1,
            self.segment_frames,
            **config.model,
            use_f0=True,
            sr=config.data.sample_rate,
            vocoder=args.vocoder,
            checkpointing=args.checkpointing,
            randomized=randomized,
        )
        if args.vocoder == "HiFi-GAN" and not last_g and args.pretrained_g in ("", "None"):
            # A near-zero source gain can suppress F0 and leave a 100 Hz frame-rate buzz.
            # Seed only the gain. The bias keeps its normal initialization and both train.
            torch.nn.init.constant_(net_g.dec.m_source.l_linear.weight, -0.8)
        if spk_dim < config.model.spk_embed_dim:
            net_g.emb_g = torch.nn.Embedding.from_pretrained(
                net_g.emb_g.weight[:spk_dim].detach().clone(), freeze=False
            )
            config.model.spk_embed_dim = spk_dim
        net_g = net_g.to(self.device)
        disc_source = last_d or args.pretrained_d
        # Use weight_norm on DiscriminatorS for fresh runs: PyTorch's flat
        # spectral_norm divides all 256 independent groups in convs.1..4 by one
        # global singular value, causing winner-take-all DC-channel collapse.
        # Still detect spectral_norm when resuming checkpoints that used it.
        scale_spectral_norm = (
            config.model.use_spectral_norm
            or discriminator_s_uses_spectral_norm(disc_source, default=False)
        )
        net_d = MultiPeriodDiscriminator(
            config.model.use_spectral_norm,
            checkpointing=args.checkpointing,
            version=args.disc_version,
            scale_spectral_norm=scale_spectral_norm,
        ).to(self.device)
        if args.torch_compile != "off":
            if (
                self.cuda_graphs
                and self.grad_accum_steps > 1
                and args.torch_compile in ("decoder", "both")
                and self.rank == 0
            ):
                print(
                    "Disabling CUDA Graphs on the decoder during gradient accumulation "
                    "to avoid duplicate replay graphs and RNG divergence; using default torch.compile."
                )
            compile_models(
                net_g,
                net_d,
                args.torch_compile,
                self.cuda_graphs,
                decoder_cuda_graphs=self.decoder_cuda_graphs,
                backend="tpu" if self.device.type == "tpu" else None,
            )

        if bf16_adamw and args.train_dtype == torch.bfloat16:
            from rvc.train.anyprecision_optimizer import AnyPrecisionAdamW

            optimizer = AnyPrecisionAdamW
            options = {}
        else:
            optimizer = torch.optim.AdamW
            options = {"fused": self.device.type == "cuda"}
        base_lr = (
            args.learning_rate
            if args.learning_rate is not None
            else config.train.learning_rate
        )
        d_ratio = args.d_lr_ratio if args.d_lr_ratio is not None else d_lr_coeff
        adam_eps = float(config.train.eps)
        self.optim_g = optimizer(
            build_optimizer_param_groups(net_g),
            base_lr * g_lr_coeff,
            betas=config.train.betas,
            eps=adam_eps,
            **options,
        )
        self.optim_d = optimizer(
            build_optimizer_param_groups(net_d),
            base_lr * d_ratio,
            betas=config.train.betas,
            eps=adam_eps,
            **options,
        )
        if args.multiscale_mel_loss:
            self.fn_mel_loss = MultiScaleMelSpectrogramLoss(
                sample_rate=config.data.sample_rate
            )
        else:
            self.fn_mel_loss = torch.nn.L1Loss()

        if self.world_size > 1:
            bucket_cap_mb = getattr(args, "ddp_bucket_cap_mb", DEFAULT_DDP_BUCKET_CAP_MB)
            net_g = wrap_ddp(
                net_g,
                self.device,
                args.reduce_dtype,
                bucket_cap_mb=bucket_cap_mb,
                static_graph=self.grad_accum_steps == 1,
            )
            net_d = wrap_ddp(
                net_d,
                self.device,
                args.reduce_dtype,
                bucket_cap_mb=bucket_cap_mb,
                static_graph=False,
            )
        self.net_g, self.net_d = net_g, net_d
        self.freeze_discriminator = self.device.type in ("cuda", "tpu") or self.world_size > 1
        self.net_d_for_generator = (
            net_d.module if self.freeze_discriminator and hasattr(net_d, "module") else net_d
        )

        self.scaler = torch.amp.GradScaler(
            enabled=self.device.type == "cuda" and args.train_dtype == torch.float16
        )

    def restore(self, last_g, last_d):
        if last_g or last_d:
            try:
                if not (last_g and last_d):
                    raise FileNotFoundError(
                        "resuming needs a G_*.pth and a D_*.pth checkpoint with the same suffix"
                    )
                reset = self.args.reset_optimizer
                _, _, _, _, scaler_dict, d_extra = load_checkpoint(
                    last_d, self.net_d, self.optim_d, reset_state=reset
                )
                _, _, _, epoch, _, extra = load_checkpoint(
                    last_g, self.net_g, self.optim_g, reset_state=reset
                )
            except Exception as e:
                print(f"Could not resume from the checkpoints in {self.args.experiment_dir}: {e}")
                print("Fix or remove them, or enable cleanup to start over from the pretrained models.")
                sys.exit(1)
            if scaler_dict:
                self.scaler.load_state_dict(scaler_dict)
            step = extra.get("step")
            if d_extra.get("step") not in (None, step):
                raise ValueError(
                    f"{os.path.basename(last_d)} was saved at step {d_extra['step']}, "
                    f"but {os.path.basename(last_g)} at step {step}."
                )
            start_batch = extra.get("epoch_step")
            if start_batch is None or start_batch >= len(self.sampler):
                epoch, start_batch = epoch + 1, 0
            self.global_step = (
                int(step)
                if step is not None
                else (epoch - 1) * len(self.sampler) + start_batch
            )
            self.pending_rng = extra.get("rng")
            return epoch, int(start_batch), extra

        self.load_pretrained(self.net_g, self.args.pretrained_g, "G", match_speakers=True)
        self.load_pretrained(self.net_d, self.args.pretrained_d, "D")
        return 1, 0, {}

    def rng_state(self):
        state = {"cpu": torch.get_rng_state()}
        if self.device.type == "cuda":
            state["cuda"] = torch.cuda.get_rng_state(self.device)
        elif self.device.type == "tpu":
            tpu_state = get_tpu_rng_state(self.device)
            if tpu_state is not None:
                state["tpu"] = tpu_state
        return state

    def restore_rng(self, state):
        if isinstance(state, list):
            state = state[self.rank] if self.rank < len(state) else None
        elif self.rank:
            state = None
        if not state:
            return
        try:
            torch.set_rng_state(state["cpu"])
            if self.device.type == "cuda" and "cuda" in state:
                torch.cuda.set_rng_state(state["cuda"], self.device)
            elif self.device.type == "tpu" and "tpu" in state:
                set_tpu_rng_state(state["tpu"], self.device)
        except (KeyError, RuntimeError, TypeError) as e:
            print(f"Could not restore the random number generator state: {e}")

    def build_lr_schedule(self, saved):
        target = {
            "total_steps": self.args.total_steps,
            "final_ratio": self.args.lr_final_ratio,
        }
        if saved and all(saved.get(key) == value for key, value in target.items()):
            self.lr_schedule = saved
            return
        start_factor = 1.0
        if self.global_step:
            group = self.optim_g.param_groups[0]
            start_factor = min(
                1.0,
                group["lr"] / group["initial_lr"] / self.warmup_ramp(self.global_step - 1),
            )
        self.lr_schedule = dict(
            target,
            start_step=max(self.global_step, self.args.warmup_steps),
            start_factor=start_factor,
        )

    def build_ema(self, last_g, ema_state):
        self.ema = GeneratorEMA(self.generator(), self.args.ema_decay)
        if ema_state is not None:
            try:
                self.ema.load_state_dict(ema_state)
                return
            except Exception as e:
                print(f"Could not restore the generator EMA from {last_g}: {e}")
        if last_g:
            print("Starting the generator EMA from the resumed weights.")

    def load_pretrained(self, net, path, label, match_speakers=False):
        if path in ("", "None"):
            return
        target = net.module if hasattr(net, "module") else net
        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=True)["model"]
            if match_speakers:
                if "emb_g.weight" not in ckpt:
                    raise KeyError("The pretrained generator has no speaker embedding.")
                speakers = target.emb_g.weight.detach().cpu().clone()
                rows = min(speakers.shape[0], ckpt["emb_g.weight"].shape[0])
                speakers[:rows] = ckpt["emb_g.weight"][:rows].to(speakers.dtype)
                ckpt["emb_g.weight"] = speakers
            target.load_state_dict(ckpt)
            del ckpt
        except Exception as e:
            print(
                "The parameters of the pretrain model such as the sample rate or architecture do not match the selected model."
            )
            print(e)
            sys.exit(1)

    def autocast(self):
        if not self.use_amp:
            return nullcontext()
        return autocast_context(
            self.device.type, enabled=True, dtype=self.args.train_dtype
        )

    def batches(self):
        if not self.cache_in_gpu:
            pending_events = []
            for batch in self.loader:
                if self.collate.pack_metadata:
                    frame_count_cpu = float(batch[-1][1].sum().item())
                    phone, pitch, pitchf, spec, wave, metadata = (
                        tensor.to(self.device) for tensor in batch
                    )
                    phone_len, spec_len, wave_len, sid = metadata.unbind()
                    yield [phone, phone_len, pitch, pitchf, spec, spec_len, wave, wave_len, sid], frame_count_cpu
                    continue
                frame_count_cpu = float(batch[5].sum().item())
                if self.input_stream is None:
                    yield [tensor.to(self.device) for tensor in batch], frame_count_cpu
                    continue
                # Keep at most one prefetched batch ahead on GPU to bound VRAM
                # while overlapping H2D transfer with the previous step's compute.
                if len(pending_events) >= 2:
                    self.input_stream.wait_event(pending_events.pop(0))
                compute = torch.cuda.current_stream(self.device)
                with torch.cuda.stream(self.input_stream):
                    inputs = [tensor.to(self.device, non_blocking=True) for tensor in batch]
                compute.wait_stream(self.input_stream)
                for tensor in inputs:
                    tensor.record_stream(compute)
                yield inputs, frame_count_cpu
                done = torch.cuda.Event()
                done.record(compute)
                pending_events.append(done)
            return
        if self.cache is None:
            loader = DataLoader(
                self.dataset, batch_size=None, num_workers=self.workers, pin_memory=True
            )
            self.cache = [
                tuple(tensor.to(self.device, non_blocking=True) for tensor in item)
                for item in loader
            ]
        for indices in self.sampler:
            batch = self.collate([self.cache[index] for index in indices])
            frame_count_cpu = float(batch[5].sum().item())
            yield [tensor.to(self.device, non_blocking=True) for tensor in batch], frame_count_cpu

    def train_epoch(self, epoch, start_batch):
        self.sampler.set_epoch(epoch, start_batch)
        self.net_g.train()
        self.net_d.train()
        self.epoch = epoch
        self.epoch_step = start_batch
        self.update_postfix()
        total_batches = len(self.sampler)
        micro = 0
        micro_target = min(self.grad_accum_steps, max(1, total_batches - self.epoch_step))
        for batch, frame_count_cpu in self.batches():
            if self.pending_rng is not None:
                self.restore_rng(self.pending_rng)
                self.pending_rng = None
            if micro == 0:
                self.set_learning_rate(epoch)
                micro_target = min(
                    self.grad_accum_steps, max(1, total_batches - self.epoch_step)
                )
            if self.grad_accum_steps == 1:
                self.train_step(batch, frame_count_cpu=frame_count_cpu)
                stepped = True
            else:
                stepped = self.train_micro_step(
                    batch,
                    micro,
                    micro_target,
                    frame_count_cpu=frame_count_cpu,
                )
                micro = 0 if stepped else micro + 1
            self.epoch_step += 1
            if not stepped:
                continue
            self.progress.update(1)
            final = self.global_step >= self.args.total_steps
            if final or self.global_step % self.args.save_every_steps == 0:
                self.save(epoch, final)
            if final:
                break

    def warmup_ramp(self, step):
        warmup = self.args.warmup_steps
        return (step + 1) / warmup if step < warmup else 1.0

    def exponential_factor(self, epoch, step):
        args, decay = self.args, self.config.train.lr_decay
        if args.lr_decay_steps:
            return decay ** (max(0, step - args.warmup_steps) / args.lr_decay_steps)
        return decay ** (epoch - 1)

    def cosine_factor(self, step):
        schedule = self.lr_schedule
        start, start_factor = schedule["start_step"], schedule["start_factor"]
        end = min(schedule["final_ratio"], start_factor)
        span = schedule["total_steps"] - 1 - start
        if span <= 0:
            progress = 0.0 if step < start else 1.0
        else:
            progress = min(1.0, max(0, step - start) / span)
        return end + (start_factor - end) * 0.5 * (1 + math.cos(math.pi * progress))

    def set_learning_rate(self, epoch):
        step = self.global_step
        if self.lr_schedule is not None:
            factor = self.cosine_factor(step)
        else:
            factor = self.exponential_factor(epoch, step)
        factor *= self.warmup_ramp(step)
        for optimizer in (self.optim_g, self.optim_d):
            for group in optimizer.param_groups:
                group["lr"] = group["initial_lr"] * factor

    def _finite_flag(self, norm):
        finite = torch.isfinite(norm)
        if self.world_size > 1:
            flag = finite.to(dtype=torch.int32)
            if dist.get_backend() == "gloo" and flag.device.type != "cpu":
                flag = flag.cpu()
            dist.all_reduce(flag, op=dist.ReduceOp.MIN)
            return flag.to(device=norm.device, dtype=torch.bool)
        return finite

    def finish_optimizer_step(
        self,
        optimizer,
        net,
        log_grad_norm,
        update_scaler,
        before_step=None,
        before_clip=None,
        label="model",
    ):
        norm = None
        clip_norm = self.args.grad_clip_norm
        scaler_enabled = self.scaler.is_enabled()
        check_finite = not scaler_enabled and (not self.args.benchmark or self.device.type == "tpu")
        # EMA has a host-side updates counter. Make this decision on every rank
        # using the config, since only rank zero owns the EMA itself.
        masked = (
            check_finite and self.device_checks and isinstance(optimizer, torch.optim.AdamW)
            and not (label == "G" and self.args.ema_decay > 0)
        )

        if scaler_enabled:
            if clip_norm > 0:
                self.scaler.unscale_(optimizer)
                if log_grad_norm and before_clip is not None:
                    before_clip()
                norm = torch.nn.utils.clip_grad_norm_(
                    net.parameters(),
                    clip_norm,
                    error_if_nonfinite=False,
                    foreach=None,
                )
            elif log_grad_norm:
                self.scaler.unscale_(optimizer)
                if before_clip is not None:
                    before_clip()
                norm = commons.grad_norm(net.parameters())
            if before_step is not None:
                before_step()
            self.scaler.step(optimizer)
            if update_scaler:
                self.scaler.update()
            return norm if log_grad_norm else None, True

        if clip_norm > 0 or log_grad_norm or check_finite:
            params = [p for p in net.parameters() if p.grad is not None]
            norm = (
                commons.grad_norm(params)
                if params
                else torch.tensor(0.0, device=self.device)
            )
            if log_grad_norm and before_clip is not None:
                before_clip()
            if check_finite:
                finite = self._finite_flag(norm)
            if check_finite and not masked and not finite.item():
                optimizer.zero_grad(set_to_none=True)
                self._skipped_steps[label] += 1
                skipped = self._skipped_steps[label]
                if self.rank == 0 and (skipped <= 10 or skipped % 50 == 0):
                    value = norm.item() if isinstance(norm, torch.Tensor) else norm
                    print(
                        f"Skipping {label} step {self.global_step + 1}: "
                        f"non-finite gradient norm ({value}) [total skipped: {skipped}]."
                    )
                return norm if log_grad_norm else None, False
            if clip_norm > 0 and params:
                if hasattr(torch.nn.utils, "clip_grads_with_norm_"):
                    torch.nn.utils.clip_grads_with_norm_(
                        params, clip_norm, norm, foreach=None
                    )
                else:
                    torch.nn.utils.clip_grad_norm_(
                        params, clip_norm, error_if_nonfinite=False, foreach=None
                    )
        if before_step is not None:
            before_step()
        if masked:
            from rvc.train.tpu_optimizer import masked_adamw_step

            masked_adamw_step(optimizer, finite)
            if self.rank == 0:
                self.device_skips[label] = self.device_skips.get(label, 0) + (~finite).int()
                if not self.args.benchmark and (log_grad_norm or self.global_step + 1 == self.args.total_steps):
                    skipped = int(self.device_skips[label].item())
                    if skipped != self._skipped_steps[label]:
                        print(f"{label} skipped {skipped} updates so far due to nonfinite gradients.")
                        self._skipped_steps[label] = skipped
            return norm if log_grad_norm else None, finite
        optimizer.step()
        return norm if log_grad_norm else None, True

    def mel_loss(self, wave, y_hat, spec, ids_slice):
        config = self.config
        if self.args.multiscale_mel_loss:
            return self.fn_mel_loss(wave, y_hat) * config.train.c_mel / 3.0
        wave_mel = spec_to_mel_torch(
            commons.slice_segments(spec, ids_slice, self.segment_frames, dim=3),
            config.data.filter_length,
            config.data.n_mel_channels,
            config.data.sample_rate,
            config.data.mel_fmin,
            config.data.mel_fmax,
        )
        y_hat_mel = mel_spectrogram_torch(
            y_hat.float().squeeze(1),
            config.data.filter_length,
            config.data.n_mel_channels,
            config.data.sample_rate,
            config.data.hop_length,
            config.data.win_length,
            config.data.mel_fmin,
            config.data.mel_fmax,
        )
        return self.fn_mel_loss(wave_mel, y_hat_mel) * config.train.c_mel

    def prepare_spec(self, spec, spec_lengths):
        if not self.defer_spec:
            return spec
        data = self.config.data
        with autocast_context(self.device.type, enabled=False):
            spec = spectrogram_torch(
                spec.squeeze(1).float(),
                data.filter_length,
                data.hop_length,
                data.win_length,
                center=False,
                padded=True,
            )
            mask = commons.sequence_mask(spec_lengths, spec.size(2)).unsqueeze(1).to(spec.dtype)
            return spec * mask

    def start_frame_count_sync(self, spec_lengths, frame_count_cpu=None):
        if self.world_size <= 1:
            return None
        # On Gloo (Windows/CPU), sum spec_lengths on CPU before H2D transfer so we
        # never force a blocking GPU-to-CPU sync at the start of a step.
        if dist.get_backend() == "gloo":
            if frame_count_cpu is not None:
                frame_count = torch.tensor(frame_count_cpu, dtype=torch.float32)
            else:
                frame_count = spec_lengths.sum(dtype=torch.float32).cpu()
        else:
            frame_count = spec_lengths.sum(dtype=torch.float32)
        return frame_count, dist.all_reduce(frame_count, async_op=True)

    def finish_frame_count_sync(self, frame_state):
        if frame_state is None:
            return None
        frame_count, frame_work = frame_state
        frame_work.wait()
        # DDP averages gradients, so divide by the mean frame count per rank.
        if frame_count.device != self.device:
            return frame_count.div_(self.world_size).to(self.device)
        return frame_count.div_(self.world_size)

    def generator_forward(self, batch, generator, audio_only=False, spec_prepared=False):
        phone, phone_lengths, pitch, pitchf, spec, spec_lengths, wave, _, sid = batch
        if not spec_prepared:
            spec = self.prepare_spec(spec, spec_lengths)
        if self.cuda_graphs:
            # All compiled calls for one crop share a lifetime through backward.
            torch.compiler.cudagraph_mark_step_begin()
        with self.autocast():
            inputs = (phone, phone_lengths, pitch, pitchf, spec, spec_lengths, sid)
            if audio_only and randomized and hasattr(generator, "discriminator_audio"):
                y_hat, ids_slice = generator.discriminator_audio(*inputs)
            else:
                y_hat, ids_slice, _, z_mask, latent = generator(*inputs)
            if self.decoder_cuda_graphs:
                # Keep the waveform alive through both discriminator calls.
                y_hat = y_hat.clone()
            if randomized:
                wave = commons.slice_segments(
                    wave,
                    ids_slice * self.config.data.hop_length,
                    self.config.train.segment_size,
                    dim=3,
                )
        if audio_only:
            return wave, y_hat
        return wave, y_hat, spec, ids_slice, z_mask, latent

    def discriminator_objective(self, wave, y_hat):
        with self.autocast():
            real, fake, _, _ = self.net_d(wave, y_hat.detach())
        return discriminator_loss(real, fake, return_details=False)[0]

    def generator_objective(self, generated, frame_count, clip_weight):
        wave, y_hat, spec, ids_slice, z_mask, (_, z_p, m_p, logs_p, _, logs_q) = generated
        # Build the mel branch first to match RVC's waveform gradient accumulation order.
        loss_mel = self.mel_loss(wave, y_hat, spec, ids_slice)
        with self.autocast():
            _, fake, fmap_r, fmap_g = self.net_d_for_generator(wave, y_hat)

        loss_kl = kl_loss(z_p, logs_q, m_p, logs_p, z_mask, frame_count) * self.config.train.c_kl
        loss_fm = feature_loss(fmap_r, fmap_g)
        loss_gen = generator_loss(fake)[0]
        # KL already uses the whole update's valid frame count. The other
        # losses are per-clip means, including when buckets have different sizes.
        if clip_weight != 1.0:
            loss_mel = loss_mel * clip_weight
            loss_fm = loss_fm * clip_weight
            loss_gen = loss_gen * clip_weight
        total = loss_gen + loss_fm + loss_mel + loss_kl
        return total, loss_gen, loss_fm, loss_mel, loss_kl

    def train_step(self, batch, frame_count_cpu=None):
        self._train_batches([batch], frame_count_cpu)

    def train_micro_step(self, batch, micro_index, total_micro_steps, frame_count_cpu=None):
        # Buffer inputs so both passes can use the group's true clip and frame counts.
        if micro_index == 0:
            self._micro_batches.clear()
            self.last_batch = None
        self._micro_batches.append((batch, frame_count_cpu))
        if micro_index + 1 < total_micro_steps:
            return False

        batches, counts = zip(*self._micro_batches)
        self._micro_batches.clear()
        self._train_batches(batches, None if None in counts else sum(counts))
        return True

    @staticmethod
    def _sync_context(model, last):
        if last or not hasattr(model, "no_sync"):
            return nullcontext()
        return model.no_sync()

    def _train_batches(self, batches, frame_count_cpu):
        self.last_batch = None
        log_grad_norms = (
            not self.args.benchmark
            and self.rank == 0
            and (self.global_step + 1) % self.log_interval == 0
        )
        accumulating = len(batches) > 1
        lengths = torch.cat([b[5] for b in batches]) if accumulating else batches[0][5]
        frame_state = self.start_frame_count_sync(lengths, frame_count_cpu)
        clips = sum(b[0].size(0) for b in batches)
        weights = [b[0].size(0) / clips for b in batches]
        spec_prepared = False
        if accumulating and self.defer_spec:
            # Compute deferred GPU STFT once per micro-batch instead of repeating it during replay.
            batches = [
                (*b[:4], self.prepare_spec(b[4], b[5]), *b[5:]) for b in batches
            ]
            spec_prepared = True

        # A single batch can reuse its generator graph. For accumulation, replay
        # the same crops, dropout and vocoder noise after updating D. Fork only
        # this rank's RNGs so the extra forward doesn't advance training RNG.
        self.optim_g.zero_grad(set_to_none=True)
        single_output = None if accumulating else self.generator_forward(batches[0], self.net_g)
        disc_sub_grad_norms = {}

        def _capture_disc_sub_norms():
            disc = self.discriminator()
            subs = getattr(disc, "discriminators", None)
            if not subs:
                return
            scale_params = [
                p
                for sub in subs
                if sub.__class__.__name__ == "DiscriminatorS"
                for p in sub.parameters()
            ]
            period_params = [
                p
                for sub in subs
                if sub.__class__.__name__ == "DiscriminatorP"
                for p in sub.parameters()
            ]
            res_params = [
                p
                for sub in subs
                if sub.__class__.__name__ == "DiscriminatorR"
                for p in sub.parameters()
            ]
            if scale_params:
                disc_sub_grad_norms["grad/norm_d_scale"] = commons.grad_norm(scale_params)
            if period_params:
                disc_sub_grad_norms["grad/norm_d_period"] = commons.grad_norm(period_params)
            if res_params:
                disc_sub_grad_norms["grad/norm_d_res"] = commons.grad_norm(res_params)

        tpu_replay_seed = None
        if (
            accumulating
            and self.device.type == "tpu"
            and get_tpu_rng_state(self.device) is None
        ):
            # When TorchTPU does not expose get/set_rng_state, deterministically
            # seed TPU RNG identically before both D and G passes so both see the
            # exact same posterior samples, vocoder noise, and dropout masks.
            tpu_replay_seed = int(torch.randint(0, 1 << 62, ()).item())

        for discriminator_step in range(d_step_per_g_step):
            last_d = discriminator_step + 1 == d_step_per_g_step
            self.optim_d.zero_grad(set_to_none=True)
            disc_losses = []
            replay = fork_rng_context(self.device) if accumulating else nullcontext()
            with replay:
                if tpu_replay_seed is not None:
                    seed_tpu_only(tpu_replay_seed)
                for i, batch in enumerate(batches):
                    if accumulating:
                        with torch.no_grad():
                            wave, y_hat = self.generator_forward(
                                batch,
                                self.generator(),
                                audio_only=True,
                                spec_prepared=spec_prepared,
                            )
                    else:
                        wave, y_hat = single_output[:2]
                    with self._sync_context(self.net_d, i == len(batches) - 1):
                        loss = self.discriminator_objective(wave, y_hat)
                        if accumulating:
                            loss = loss * weights[i]
                        self.scaler.scale(loss).backward()
                    disc_losses.append(loss.detach())
            grad_norm_d, _ = self.finish_optimizer_step(
                self.optim_d,
                self.net_d,
                log_grad_norms and last_d,
                update_scaler=not last_d,
                before_clip=_capture_disc_sub_norms if (log_grad_norms and last_d) else None,
                label="D",
            )

        self.optim_d.zero_grad(set_to_none=True)
        frame_count = self.finish_frame_count_sync(frame_state)
        if accumulating and frame_count is None:
            frame_count = lengths.sum(dtype=torch.float32)

        # Every generator gradient must see the updated discriminator.
        if self.freeze_discriminator:
            self.net_d.requires_grad_(False)
        try:
            if tpu_replay_seed is not None:
                seed_tpu_only(tpu_replay_seed)
            losses = None
            for i, batch in enumerate(batches):
                with self._sync_context(self.net_g, i == len(batches) - 1):
                    generated = (
                        self.generator_forward(
                            batch, self.net_g, spec_prepared=spec_prepared
                        )
                        if accumulating
                        else single_output
                    )
                    total, adv, fm, mel, kl = self.generator_objective(
                        generated, frame_count, weights[i]
                    )
                    self.scaler.scale(total).backward()
                if not self.args.benchmark:
                    values = torch.stack(
                        [t.detach() for t in (total, disc_losses[i], adv, fm, mel, kl)]
                    ).float()
                    losses = values if losses is None else losses + values
                    if i == len(batches) - 1:
                        spec, ids_slice = generated[2:4]
                        self.last_batch = (spec, ids_slice, generated[1].detach())
                elif self.device.type == "tpu":
                    self.benchmark_losses.add_(torch.stack((total.detach(), disc_losses[i])).float())
                del generated
        finally:
            if self.freeze_discriminator:
                self.net_d.requires_grad_(True)

        grad_norm_g, g_stepped = self.finish_optimizer_step(
            self.optim_g,
            self.net_g,
            log_grad_norms,
            update_scaler=True,
            before_step=self.exporter.wait_for_staging if self.exporter else None,
            label="G",
        )
        if self.ema is not None and g_stepped:
            self.ema.update()
        self.global_step += 1
        if not self.args.benchmark:
            self.record_losses(losses, (grad_norm_d, grad_norm_g), disc_sub_grad_norms)

    @staticmethod
    def _effective_conv_weight_2d(conv):
        """Read a conv layer's effective weight reshaped to 2D without mutating spectral_norm state."""

        def _read(tensor):
            t = tensor.detach()
            if t.device.type == "tpu":
                t = t.cpu()
            return t.float()

        plist = getattr(getattr(conv, "parametrizations", None), "weight", None)
        if plist is not None:
            if hasattr(plist, "original0") and hasattr(plist, "original1"):
                g = _read(plist.original0)
                v = _read(plist.original1)
                v_flat = v.reshape(v.shape[0], -1)
                v_norm = torch.linalg.vector_norm(v_flat, dim=1, keepdim=True).clamp(min=1e-12)
                return v_flat * (g.reshape(v.shape[0], 1) / v_norm)
            if hasattr(plist, "original"):
                orig = _read(plist.original)
                orig_2d = orig.reshape(orig.shape[0], -1)
                if len(plist) > 0 and hasattr(plist[0], "_u") and hasattr(plist[0], "_v"):
                    u = _read(plist[0]._u)
                    v = _read(plist[0]._v)
                    sigma = torch.dot(u, torch.mv(orig_2d, v)).abs().clamp(min=1e-12)
                    return orig_2d / sigma
                return orig_2d
        w = _read(conv.weight)
        return w.reshape(w.shape[0], -1)

    @classmethod
    @torch.no_grad()
    def _discriminator_diagnostics(cls, disc):
        """Track DiscriminatorP final-layer top singular value and effective rank without touching RNG."""
        sv1_values = []
        eff_rank_values = []
        for sub in getattr(disc, "discriminators", ()):
            if sub.__class__.__name__ != "DiscriminatorP" or not getattr(sub, "convs", None):
                continue
            w_2d = cls._effective_conv_weight_2d(sub.convs[-1])
            if w_2d.device.type == "tpu":
                w_2d = w_2d.cpu()
            row_sq = w_2d.pow(2).sum(dim=1)
            frob2 = row_sq.sum()
            # Deterministic power iteration seeded from the largest-norm row (zero RNG mutation).
            v = w_2d[row_sq.argmax()]
            v = v / v.norm().clamp(min=1e-12)
            for _ in range(15):
                u = torch.mv(w_2d, v)
                u = u / u.norm().clamp(min=1e-12)
                v = torch.mv(w_2d.t(), u)
                v = v / v.norm().clamp(min=1e-12)
            sv1 = torch.mv(w_2d, v).norm()
            sv1_values.append(sv1)
            eff_rank_values.append(frob2 / sv1.pow(2).clamp(min=1e-12))
        if not sv1_values:
            return {}
        stats = torch.stack(
            (torch.stack(sv1_values).max(), torch.stack(eff_rank_values).min())
        ).cpu().tolist()
        return {
            "diag/disc_p_convs4_sv1": float(stats[0]),
            "diag/disc_p_convs4_eff_rank": float(stats[1]),
        }

    def record_losses(self, losses, grad_norms, extra_grad_norms=None):
        if isinstance(losses, torch.Tensor):
            self.loss_sums.add_(losses.detach().float())
        else:
            self.loss_sums.add_(torch.stack([loss.detach() for loss in losses]).float())
        self.batch_count += 1
        if self.global_step % self.log_interval != 0:
            return
        totals = torch.cat((self.loss_sums, self.loss_sums.new_tensor([self.batch_count])))
        if self.world_size > 1:
            backend = dist.get_backend()
            if backend == "gloo" and totals.device.type != "cpu":
                totals = totals.cpu()
            if backend == "tpu_dist":
                dist.all_reduce(totals, op=dist.ReduceOp.SUM)
            else:
                dist.reduce(totals, dst=0, op=dist.ReduceOp.SUM)
        if self.rank == 0:
            loss_values = (totals[:-1] / totals[-1]).cpu().tolist()
            self.logged_losses = (loss_values[0], loss_values[1], loss_values[4])
            self.update_postfix()
            gradient_values = [
                float(value.item()) if isinstance(value, torch.Tensor) else float(value)
                for value in grad_norms
            ]
            scalars = {
                "loss/g/total": loss_values[0],
                "loss/d/adv": loss_values[1],
                "learning_rate": self.optim_g.param_groups[0]["lr"],
                "loss/g/adv": loss_values[2],
                "loss/g/fm": loss_values[3],
                "loss/g/mel": loss_values[4],
                "loss/g/kl": loss_values[5],
                "grad/norm_d": gradient_values[0],
                "grad/norm_g": gradient_values[1],
            }
            if extra_grad_norms:
                for key, value in extra_grad_norms.items():
                    scalars[key] = (
                        float(value.item()) if isinstance(value, torch.Tensor) else float(value)
                    )
            scalars.update(self._discriminator_diagnostics(self.discriminator()))
            if self.last_batch is not None:
                y_hat = self.last_batch[2]
                scalars["diag/g_dc_abs"] = float(
                    y_hat.float().mean(dim=-1).abs().mean().item()
                )
            summarize(
                writer=self.writer,
                global_step=self.global_step,
                scalars=scalars,
            )
        self.loss_sums.zero_()
        self.batch_count = 0

    def generator(self):
        return self.net_g.module if hasattr(self.net_g, "module") else self.net_g

    def discriminator(self):
        return self.net_d.module if hasattr(self.net_d, "module") else self.net_d

    def export_state_dict(self):
        return self.ema.weights if self.ema is not None else self.generator().state_dict()

    def weights_path(self, epoch):
        return os.path.join(
            self.args.experiment_dir,
            f"{self.args.model_name}_{epoch}e_{self.global_step}s.pth",
        )

    def export_arguments(self, epoch):
        return dict(
            sr=self.config.data.sample_rate,
            name=self.args.model_name,
            epoch=epoch,
            step=self.global_step,
            hps=self.config,
            vocoder=self.args.vocoder,
            version=self.args.version,
            verbose=False,
        )

    def summarize_mels(self, spec, ids_slice, y_hat):
        config = self.config
        mel = spec_to_mel_torch(
            spec,
            config.data.filter_length,
            config.data.n_mel_channels,
            config.data.sample_rate,
            config.data.mel_fmin,
            config.data.mel_fmax,
        )
        y_mel = (
            commons.slice_segments(mel, ids_slice, self.segment_frames, dim=3)
            if randomized
            else mel
        )
        y_hat_mel = mel_spectrogram_torch(
            y_hat.float().squeeze(1),
            config.data.filter_length,
            config.data.n_mel_channels,
            config.data.sample_rate,
            config.data.hop_length,
            config.data.win_length,
            config.data.mel_fmin,
            config.data.mel_fmax,
        )
        summarize(
            writer=self.writer,
            global_step=self.global_step,
            images={
                "slice/mel_org": plot_spectrogram_to_numpy(y_mel[0].data.cpu().numpy()),
                "slice/mel_gen": plot_spectrogram_to_numpy(y_hat_mel[0].data.cpu().numpy()),
                "all/mel": plot_spectrogram_to_numpy(mel[0].data.cpu().numpy()),
            },
        )

    def save(self, epoch, final):
        rng = [self.rng_state()]
        if self.world_size > 1:
            gathered = [None] * self.world_size if self.rank == 0 else None
            dist.gather_object(rng[0], gathered, dst=0)
            rng = gathered
        if self.rank != 0:
            return
        args = self.args
        self.summarize_mels(*self.last_batch)
        weights = self.weights_path(epoch)
        if (args.save_every_weights or final) and not os.path.exists(weights):
            self.exporter.submit(
                state_dict=self.export_state_dict(),
                export_dtype=args.export_dtype,
                model_path=weights,
                **self.export_arguments(epoch),
            )

        suffix = LATEST_CHECKPOINT_SUFFIX if args.save_only_latest else self.global_step
        generator_extra = {
            "step": self.global_step,
            "epoch_step": self.epoch_step,
            "rng": rng,
        }
        if self.ema is not None:
            generator_extra["ema"] = self.ema.state_dict()
        if self.lr_schedule is not None:
            generator_extra["lr_schedule"] = self.lr_schedule
        paths = []
        for prefix, net, optimizer, extra in (
            ("D", self.net_d, self.optim_d, {"step": self.global_step}),
            ("G", self.net_g, self.optim_g, generator_extra),
        ):
            path = os.path.join(args.experiment_dir, f"{prefix}_{suffix}.pth")
            save_checkpoint(
                net,
                optimizer,
                optimizer.param_groups[0]["initial_lr"],
                epoch,
                f"{path}.tmp",
                self.scaler,
                extra,
            )
            paths.append(path)
        for path in paths:
            os.replace(f"{path}.tmp", path)
        if final:
            self.exporter.wait_for_completion()


if __name__ == "__main__":
    torch.multiprocessing.set_start_method("spawn")
    main()
