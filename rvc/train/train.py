import os
import sys

os.environ["USE_LIBUV"] = "0" if sys.platform == "win32" else "1"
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
from typing import NamedTuple

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from tqdm import tqdm

now_dir = os.getcwd()
sys.path.append(os.path.join(now_dir))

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
    _extend_appended_discriminators,
    load_checkpoint,
    load_wav_to_torch,
    plot_spectrogram_to_numpy,
    replace_keys_in_dict,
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
DISC_JITTER_SHIFT = 256
SCRATCH_PQMF_G_WARMUP_STEPS = 1000
UPSAMPLE_EO_WEIGHT = 4.0
NYQUIST_MIRROR_WEIGHT = 40.0
FINETUNE_FS2_MIRROR_WEIGHT = 3.0
FINETUNE_MRD_BAND_WEIGHTS = (1.0, 1.0, 0.7, 0.25, 0.05)
FINETUNE_MRD_LR_MULT = 0.15
FINETUNE_MRD_LR_WARMUP_STEPS = 200
FINETUNE_MRD_G_WEIGHT = 0.3
FINETUNE_MRD_G_WARMUP_STEPS = 500
LOG1P_MRD_G_WARMUP_STEPS = 1000
LOG1P_MRD_G_WEIGHT = 1.0
FP16_D_INIT_SCALE = 2048.0
FP16_G_INIT_SCALE = 512.0
FP16_MIN_SCALE = 1.0
FP16_MAX_SCALE = 65536.0
CONVERT_PRETRAIN_RESET_PREFIXES = ("dec.", "enc_q.pre.", "emb_g.")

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
                    if "enc_q" in key or "combd_projs" in key:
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
        return {
            key: value.detach().to(
                device="cpu",
                dtype=export_dtype if value.is_floating_point() else value.dtype,
                copy=True,
            )
            for key, value in state_dict.items()
            if "enc_q" not in key and "combd_projs" not in key
        }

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
            if "enc_q" not in key and "combd_projs" not in key
        }
        self.weights = {key: value.clone() for key, value in live.items()}
        float_keys = [key for key, value in live.items() if value.is_floating_point()]
        self.live_floats = [live[key] for key in float_keys]
        self.ema_floats = [self.weights[key] for key in float_keys]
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
        torch._foreach_lerp_(self.ema_floats, self.live_floats, 1 - decay)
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
    parser.add_argument("--gpus", default="0", help="CUDA device indices joined by -, such as 0-1.")
    parser.add_argument(
        "--precision",
        choices=("auto", *PRECISION_MODES),
        default="auto",
        help=(
            "Training mixed-precision mode: fp16_bf16 (G=FP16 + D=BF16, fastest default on Ampere+), "
            "fp32_bf16 (G=FP32/TF32 + D=BF16, no GradScaler), fp16, bf16, fp32, or auto (read assets/config.json)."
        ),
    )
    parser.add_argument(
        "--ddp-reduce-dtype",
        choices=("auto", "fp32", "bf16", "fp16"),
        default="auto",
        help=(
            "Gradient communication precision. Auto uses BF16 on Ampere+ NCCL GPUs for mixed-precision "
            "training and FP32 otherwise."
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
    parser.add_argument(
        "--convert-pretrain",
        action="store_true",
        help=(
            "Convert a pretrained generator (e.g. 22 kHz to 32 kHz): keep enc_p, flow, "
            "enc_q.enc, and enc_q.proj finetuneable while training enc_q.pre, all of dec, "
            "emb_g, discriminator (D), and optimizers/scalers from scratch."
        ),
    )
    parser.add_argument("--vocoder", choices=VOCODERS, default="HiFi-GAN")
    parser.add_argument("--version", choices=("v1", "v2"), default="v2")
    parser.add_argument(
        "--v3-discriminator",
        action="store_true",
        help="Use 5 period and 3 multi-resolution STFT discriminators alongside the scale branch.",
    )
    parser.add_argument(
        "--full-msd",
        action="store_true",
        help="Replace the compact waveform discriminator with HiFi-GAN's full three-scale MSD.",
    )
    parser.add_argument(
        "--multiscale-mel-loss",
        action="store_true",
        help="Use multi-scale mel spectrogram loss instead of single-scale mel L1 loss.",
    )
    parser.add_argument(
        "--speaker-cond-lr-boost",
        action="store_true",
        help="Apply a decaying LR boost to emb_g and speaker conditioning layers during multi-speaker training.",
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

    if args.cuda_graphs and args.torch_compile == "off":
        parser.error("--cuda-graphs requires --torch-compile decoder, discriminator or both.")
    if not 0 <= args.pad_to_frames <= 900:
        parser.error("--pad-to-frames must be between 0 and 900.")
    if args.benchmark and args.cleanup:
        parser.error("--benchmark cannot be combined with --cleanup.")
    try:
        args.gpu_ids = parse_gpu_ids(args.gpus)
    except ValueError as error:
        parser.error(str(error))
    if args.benchmark and len(args.gpu_ids) > 1 and not torch.cuda.is_available():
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
    if args.version != "v2":
        parser.error("Only RVC v2 training is supported.")
    if args.sample_rate not in (22000, 32000):
        parser.error("Only 22000 and 32000 Hz training are supported.")
    if args.convert_pretrain:
        if args.vocoder != "HiFi-GAN":
            parser.error("--convert-pretrain is only supported for HiFi-GAN.")
        if not args.default_pretrained and args.pretrained_g in ("", "None"):
            parser.error("--convert-pretrain requires --default-pretrained or --pretrained-g.")
        args.pretrained_d = ""

    args.experiment_dir = os.path.join(now_dir, "logs", args.model_name)
    args.configured_precision = (
        configured_precision() if args.precision == "auto" else args.precision
    )
    args.train_dtype = torch.float32
    args.d_train_dtype = None
    args.export_dtype = torch.float32
    args.reduce_dtype = torch.float32
    if args.sample_rate == 22000:
        args.full_msd = True
        args.multiscale_mel_loss = True
        args.v3_discriminator = True
    args.disc_version = "v3" if args.v3_discriminator else args.version
    return args


def available_cpu_count():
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


PRECISION_MODES = ("fp16_bf16", "fp32_bf16", "fp16", "bf16", "fp32")
DEFAULT_PRECISION = "fp16_bf16"


def configured_precision():
    try:
        with open(
            os.path.join(now_dir, "assets", "config.json"), "r", encoding="utf-8"
        ) as f:
            value = str(json.load(f).get("precision", DEFAULT_PRECISION)).lower()
            return value if value in PRECISION_MODES else DEFAULT_PRECISION
    except (FileNotFoundError, json.JSONDecodeError, KeyError, AttributeError):
        return DEFAULT_PRECISION


def resolve_train_dtypes(precision, cuda_available, bf16_supported, device_names=()):
    precision = str(precision).lower()
    if not cuda_available:
        return torch.float32, torch.float32, torch.float32, []

    unreliable = [
        name for name in device_names if "GTX16" in name.upper().replace(" ", "")
    ]
    if precision == "fp16_bf16":
        if unreliable:
            return torch.float32, torch.float32, torch.float32, unreliable
        if bf16_supported:
            return torch.float16, torch.bfloat16, torch.float16, []
        return torch.float16, torch.float16, torch.float16, []
    if precision == "fp32_bf16":
        if bf16_supported:
            return torch.float32, torch.bfloat16, torch.float32, []
        return torch.float32, torch.float32, torch.float32, []
    if precision == "bf16":
        if bf16_supported:
            return torch.bfloat16, torch.bfloat16, torch.float16, []
        return torch.float32, torch.float32, torch.float32, []
    if precision == "fp16":
        if unreliable:
            return torch.float32, torch.float32, torch.float32, unreliable
        return torch.float16, torch.float16, torch.float16, []
    return torch.float32, torch.float32, torch.float32, []


def resolve_train_dtype(precision, cuda_available, bf16_supported, device_names=()):
    g_dtype, _, export_dtype, unreliable = resolve_train_dtypes(
        precision, cuda_available, bf16_supported, device_names=device_names
    )
    return g_dtype, export_dtype, unreliable


def configured_train_dtype():
    precision = configured_precision()
    cuda_available = torch.cuda.is_available()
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
    wavs = glob.glob(
        os.path.join(args.experiment_dir, "sliced_audios", f"*.{dataset_format}")
    )
    if not wavs:
        print(f"No {dataset_format} file found.")
        return
    _, sr = load_wav_to_torch(wavs[0])
    if sr != config.data.sample_rate:
        print(
            f"Error: Pretrained model sample rate ({config.data.sample_rate} Hz) does not match dataset audio sample rate ({sr} Hz)."
        )
        sys.exit(1)


def remove_previous_attempt(experiment_dir):
    for root, dirs, files in os.walk(experiment_dir, topdown=False):
        for name in files:
            file_name, file_extension = os.path.splitext(name)
            if (
                file_extension in (".0", ".pth")
                or name.endswith((".spec.pt", ".pth.tmp"))
                or (file_name.startswith("added") and file_extension == ".index")
            ):
                os.remove(os.path.join(root, name))
        for name in dirs:
            if name == "eval":
                folder_path = os.path.join(root, name)
                for item in os.listdir(folder_path):
                    item_path = os.path.join(folder_path, item)
                    if os.path.isfile(item_path):
                        os.remove(item_path)
                os.rmdir(folder_path)


def cpu_allreduce_hook(group, bucket):
    buffer = bucket.buffer()
    work = dist.all_reduce(buffer.cpu(), group=group, async_op=True)
    world_size = dist.get_world_size(group)

    def unstage(future):
        return buffer.copy_(future.value()[0].div_(world_size))

    return work.get_future().then(unstage)


def make_compress_hook(dtype):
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


def ddp_reduce_dtype(args, device_ids, capabilities=None):
    if len(device_ids) == 1 or args.ddp_reduce_dtype == "fp32":
        return torch.float32
    if (
        args.ddp_reduce_dtype == "auto"
        and args.train_dtype == torch.float32
        and getattr(args, "d_train_dtype", None) in (None, torch.float32)
    ):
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
    return torch.float32


SPEAKER_COND_BOOST_MAX = 10.0
SPEAKER_COND_BOOST_STEPS = 10000
SPEAKER_COND_LAYER_BOOST_MIN = 2.5
SPEAKER_EMB_BOOST_MIN = 5.0
CONVERT_PRETRAIN_EMB_BOOST_MAX = 5.0
RESUME_SPEAKER_COND_BOOST_MAX = 5.0
RESUME_COND_LAYER_BOOST_MAX = 8.0
RESUME_COND_LAYER_BOOST_STEPS = 15000
SPEAKER_MATCH_CLIPS = 8
SPEAKER_MATCH_TOP_K = 4
SPEAKER_MATCH_COARSE_THRESHOLD = 160
SPEAKER_MATCH_COARSE_TOP_N = 24
SPEAKER_MATCH_BLEND_TOLERANCE = 1.015


def _activation_matched_speaker_vector(
    vec,
    valid_rows,
    dec_cond_weight=None,
    target_dc_norm=None,
    max_norm=None,
):
    vec_f = vec.detach().float().reshape(-1)
    vec_norm = float(vec_f.norm().item())
    if not math.isfinite(vec_norm) or vec_norm <= 1e-6:
        return None
    row_norms = valid_rows.norm(dim=1)
    norm_cap = float(row_norms.median().item()) if max_norm is None else float(max_norm)
    scale = norm_cap / vec_norm
    if dec_cond_weight is not None:
        dc_w = dec_cond_weight.detach().float()
        if dc_w.ndim == 3 and dc_w.shape[-1] == 1:
            dc_w = dc_w.squeeze(-1)
        if dc_w.ndim == 2 and dc_w.shape[1] == vec_f.shape[0]:
            if target_dc_norm is None:
                target_dc_norm = float((valid_rows @ dc_w.T).norm(dim=1).median().item())
            vec_dc_norm = float((dc_w @ vec_f).norm().item())
            if math.isfinite(target_dc_norm) and target_dc_norm > 1e-6 and vec_dc_norm > 1e-6:
                scale = min(target_dc_norm / vec_dc_norm, norm_cap / vec_norm)
    result = vec_f * scale
    if not torch.isfinite(result).all():
        return None
    return result


def speaker_cond_lr_multiplier(
    step,
    role,
    convert_pretrain=False,
    cond_boost_start=0,
    cond_boost_max=None,
    cond_layer_boost_start=0,
    cond_layer_boost_max=None,
    cond_layer_boost_steps=None,
):
    if role == "finetune_mrd":
        ramp = (
            min(1.0, (max(0, int(step)) + 1) / FINETUNE_MRD_LR_WARMUP_STEPS)
            if FINETUNE_MRD_LR_WARMUP_STEPS > 0
            else 1.0
        )
        return FINETUNE_MRD_LR_MULT * ramp
    if role not in ("cond", "cond_layer", "emb"):
        return 1.0
    steps = SPEAKER_COND_BOOST_STEPS
    if convert_pretrain:
        if role in ("cond", "cond_layer"):
            return 1.0
        peak = CONVERT_PRETRAIN_EMB_BOOST_MAX
        floor = SPEAKER_EMB_BOOST_MIN
        elapsed = max(0, int(step))
    elif role == "cond":
        peak = (
            SPEAKER_COND_BOOST_MAX
            if cond_boost_max is None
            else float(cond_boost_max)
        )
        floor = 1.0
        elapsed = max(0, int(step) - int(cond_boost_start))
    elif role == "cond_layer":
        peak = (
            SPEAKER_COND_BOOST_MAX
            if cond_layer_boost_max is None
            else float(cond_layer_boost_max)
        )
        floor = SPEAKER_COND_LAYER_BOOST_MIN
        elapsed = max(0, int(step) - int(cond_layer_boost_start))
        if cond_layer_boost_steps is not None:
            steps = int(cond_layer_boost_steps)
    else:
        peak = SPEAKER_COND_BOOST_MAX
        floor = SPEAKER_EMB_BOOST_MIN
        elapsed = max(0, int(step))
    progress = min(1.0, elapsed / max(1, steps))
    return floor + (peak - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))


def resolve_default_learning_rates(config, args, last_g=None):
    base_lr = (
        float(args.learning_rate)
        if args.learning_rate is not None
        else float(config.train.learning_rate)
    )
    default_d_ratio = float(getattr(config.train, "d_lr_ratio", d_lr_coeff))
    d_ratio = float(args.d_lr_ratio) if args.d_lr_ratio is not None else default_d_ratio
    return base_lr, d_ratio


def resolve_lr_schedule(args, last_g=None, saved_schedule=None):
    requested = str(getattr(args, "lr_schedule", "exponential")).lower()
    return "cosine" if requested == "cosine" else "exponential"


def is_single_speaker_pretrained_finetune(
    args, spk_embed_dim, last_g=None, saved_flag=None
):
    if int(spk_embed_dim) != 1 or bool(getattr(args, "convert_pretrain", False)):
        return False
    if saved_flag is not None:
        return bool(saved_flag)
    return bool(
        getattr(args, "default_pretrained", False)
        or getattr(args, "pretrained_g", "") not in ("", "None")
        or getattr(args, "pretrained_d", "") not in ("", "None")
    )


def build_optimizer_param_groups(
    model,
    weight_decay=DEFAULT_WEIGHT_DECAY,
    split_speaker_cond=False,
    split_finetune_mrd=False,
):
    embedding_ids = {
        id(module.weight)
        for module in model.modules()
        if isinstance(module, torch.nn.Embedding)
    }
    mrd_ids = (
        {
            id(p)
            for sub in getattr(model, "discriminators", ())
            if sub.__class__.__name__ == "DiscriminatorR"
            for p in sub.parameters()
        }
        if split_finetune_mrd
        else set()
    )
    (
        kernels,
        other,
        cond_params,
        cond_layer_params,
        emb_params,
        mrd_kernels,
        mrd_other,
    ) = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if split_speaker_cond and name == "emb_g.weight":
            emb_params.append(param)
            continue
        if split_speaker_cond and name.startswith("dec.cond."):
            cond_params.append(param)
            continue
        if split_speaker_cond and ".cond_layer." in name:
            cond_layer_params.append(param)
            continue
        is_no_decay = (
            id(param) in embedding_ids
            or param.ndim <= 1
            or name.endswith(
                (
                    ".bias",
                    ".original1",
                    ".weight_v",
                )
            )
        )
        if id(param) in mrd_ids:
            if is_no_decay:
                mrd_other.append(param)
            else:
                mrd_kernels.append(param)
            continue
        if is_no_decay:
            other.append(param)
        else:
            kernels.append(param)
    groups = []
    if kernels:
        groups.append({"params": kernels, "weight_decay": weight_decay})
    if other:
        groups.append({"params": other, "weight_decay": weight_decay})
    if cond_params:
        groups.append(
            {"params": cond_params, "weight_decay": weight_decay, "lr_role": "cond"}
        )
    if cond_layer_params:
        groups.append(
            {
                "params": cond_layer_params,
                "weight_decay": weight_decay,
                "lr_role": "cond_layer",
            }
        )
    if emb_params:
        groups.append(
            {"params": emb_params, "weight_decay": weight_decay, "lr_role": "emb"}
        )
    if mrd_kernels:
        groups.append(
            {
                "params": mrd_kernels,
                "weight_decay": weight_decay,
                "lr_role": "finetune_mrd",
            }
        )
    if mrd_other:
        groups.append(
            {
                "params": mrd_other,
                "weight_decay": weight_decay,
                "lr_role": "finetune_mrd",
            }
        )
    return groups


def jitter_discriminator_pair(
    wave, y_hat, max_shift=DISC_JITTER_SHIFT, generator=None, intermediates=None
):
    if intermediates is None:
        length = min(wave.size(-1), y_hat.size(-1))
        if max_shift <= 0 or length <= max_shift * 2:
            return wave, y_hat
        offset = int(torch.randint(0, max_shift, (), generator=generator).item())
        out_len = length - max_shift
        return (
            wave[..., offset : offset + out_len].contiguous(),
            y_hat[..., offset : offset + out_len].contiguous(),
        )

    y_f2, y_f4 = intermediates
    stride = 4
    length = min(
        wave.size(-1), y_hat.size(-1), y_f2.size(-1) * 2, y_f4.size(-1) * 4
    )
    length = (length // stride) * stride
    shift_steps = max_shift // stride
    aligned_shift = shift_steps * stride
    if shift_steps <= 0 or length <= aligned_shift * 2:
        return (
            wave[..., :length].contiguous(),
            y_hat[..., :length].contiguous(),
            (
                y_f2[..., : length // 2].contiguous(),
                y_f4[..., : length // 4].contiguous(),
            ),
        )
    offset = int(torch.randint(0, shift_steps, (), generator=generator).item()) * stride
    out_len = length - aligned_shift
    return (
        wave[..., offset : offset + out_len].contiguous(),
        y_hat[..., offset : offset + out_len].contiguous(),
        (
            y_f2[..., offset // 2 : (offset + out_len) // 2].contiguous(),
            y_f4[..., offset // 4 : (offset + out_len) // 4].contiguous(),
        ),
    )


def upsample_anti_imaging_loss(generator):
    dec = getattr(generator, "dec", None)
    ups = getattr(dec, "ups", None)
    if not ups:
        return None
    losses = []
    for up in ups:
        if getattr(up, "stride", None) != (2,):
            continue
        weight = up.weight.float()
        if weight.ndim != 3 or weight.size(-1) % 2 != 0:
            continue
        diff = weight[..., 0::2].sum(dim=-1) - weight[..., 1::2].sum(dim=-1)
        losses.append(diff.pow(2).sum() / (weight.pow(2).sum() + 1e-12))
    if not losses:
        return None
    return sum(losses)


_NYQUIST_MIRROR_WINDOWS = {}


def _nyquist_mirror_axes(
    y,
    n_fft=512,
    hop_length=128,
    *,
    detach_lo_and_denom=False,
    fs2_only=False,
    eps=1e-5,
):
    with torch.amp.autocast(device_type=y.device.type, enabled=False):
        wav = y.float()
        if wav.ndim == 3:
            wav = wav.squeeze(1)
        elif wav.ndim == 1:
            wav = wav.unsqueeze(0)
        if wav.size(-1) < n_fft:
            return None
        key = (n_fft, wav.device)
        window = _NYQUIST_MIRROR_WINDOWS.get(key)
        if window is None:
            window = torch.hann_window(n_fft, device=wav.device, dtype=torch.float32)
            _NYQUIST_MIRROR_WINDOWS[key] = window
        spec = torch.stft(
            wav,
            n_fft=n_fft,
            hop_length=hop_length,
            window=window,
            center=False,
            return_complex=True,
        )
        half = n_fft // 4
        quarter = n_fft // 8
        if quarter <= 4:
            return None

        def pair_coh(lo, hi, *, conj_lo=False):
            lo_use = lo.detach() if detach_lo_and_denom else lo
            prod = (lo_use.conj() * hi) if conj_lo else (lo_use * hi)
            cross = prod.mean(dim=2)
            cross_sq = cross.real.pow(2) + cross.imag.pow(2)
            lo_pow = (lo_use.real.pow(2) + lo_use.imag.pow(2)).mean(dim=2)
            hi_for_pow = hi.detach() if detach_lo_and_denom else hi
            hi_pow = (hi_for_pow.real.pow(2) + hi_for_pow.imag.pow(2)).mean(dim=2)
            coh2 = cross_sq / ((lo_pow + eps) * (hi_pow + eps * lo_pow + eps))
            lo_pow_d = lo_pow.detach()
            w_lo = lo_pow_d / (lo_pow_d.sum(dim=1, keepdim=True) + eps)
            weights = 0.75 * w_lo + (0.25 / coh2.size(1))
            return coh2, weights

        ax_u3 = pair_coh(
            spec[:, 2 : half - 2, :],
            torch.flip(spec[:, half + 3 : n_fft // 2 - 1, :], dims=[1]),
            conj_lo=False,
        )
        if fs2_only:
            return (ax_u3,)
        lo2 = spec[:, 2 : quarter - 2, :]
        ax_u2_lo = pair_coh(
            lo2,
            torch.flip(spec[:, quarter + 3 : half - 1, :], dims=[1]),
            conj_lo=False,
        )
        ax_u2_hi = pair_coh(
            lo2,
            spec[:, half + 2 : half + quarter - 2, :],
            conj_lo=True,
        )
        return ax_u3, ax_u2_lo, ax_u2_hi


def nyquist_mirror_energy(y, n_fft=512, hop_length=128):
    axes = _nyquist_mirror_axes(y, n_fft=n_fft, hop_length=hop_length)
    if axes is None:
        return y.new_zeros((), dtype=torch.float32)
    m_u3, m_u2_lo, m_u2_hi = [(c * w).sum(dim=1).mean() for c, w in axes]
    return 0.5 * m_u3 + 0.25 * (m_u2_lo + m_u2_hi)


def nyquist_mirror_loss(y_hat, wave, *, return_raw=False):
    length = min(y_hat.size(-1), wave.size(-1))
    if length < 512:
        zero = y_hat.new_zeros((), dtype=torch.float32)
        return (zero, zero) if return_raw else zero
    y_hat = y_hat[..., :length]
    wave = wave[..., :length]
    with torch.no_grad():
        real_axes = _nyquist_mirror_axes(wave.detach())
        if real_axes is None:
            zero = y_hat.new_zeros((), dtype=torch.float32)
            return (zero, zero) if return_raw else zero
        floors = [
            torch.maximum(rc, (rc * rw).sum(dim=1).mean() * 2.0)
            for rc, rw in real_axes
        ]
    fake_axes = _nyquist_mirror_axes(y_hat, detach_lo_and_denom=True)
    ex_u3, ex_u2_lo, ex_u2_hi = [
        (torch.nn.functional.relu(fc - fl) * fw).sum(dim=1).mean()
        for (fc, fw), fl in zip(fake_axes, floors)
    ]
    excess = ex_u3 + 0.5 * (ex_u2_lo + ex_u2_hi)
    r_u3, r_u2_lo, r_u2_hi = [(fc.detach() * fw).sum(dim=1).mean() for fc, fw in fake_axes]
    raw = 0.5 * r_u3 + 0.25 * (r_u2_lo + r_u2_hi)
    return (excess, raw) if return_raw else excess


def nyquist_fs2_mean_loss(y_hat, wave, *, return_raw=False):
    length = min(y_hat.size(-1), wave.size(-1))
    if length < 512:
        zero = y_hat.new_zeros((), dtype=torch.float32)
        return (zero, zero) if return_raw else zero
    y_hat = y_hat[..., :length]
    wave = wave[..., :length]
    with torch.no_grad():
        real_axes = _nyquist_mirror_axes(wave.detach(), fs2_only=True)
        if real_axes is None:
            zero = y_hat.new_zeros((), dtype=torch.float32)
            return (zero, zero) if return_raw else zero
        rc, rw = real_axes[0]
        real_floor = (rc * rw).sum(dim=1).mean() * 1.5
    fake_axes = _nyquist_mirror_axes(y_hat, detach_lo_and_denom=True, fs2_only=True)
    fc, fw = fake_axes[0]
    fake_mean = (fc * fw).sum(dim=1).mean()
    excess = torch.nn.functional.relu(fake_mean - real_floor)
    raw = fake_mean.detach()
    return (excess, raw) if return_raw else excess


class DiscriminatorInfo(NamedTuple):
    version: str
    full_msd: bool
    has_mrd: bool = False
    hybrid_msd: bool = False


def discriminator_checkpoint_info(checkpoint_path):
    if not checkpoint_path or checkpoint_path == "None":
        return None
    try:
        ckpt = torch.load(checkpoint_path, map_location="meta", weights_only=True)
        state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else None
    except Exception:
        return None
    if not isinstance(state, dict):
        return None

    b0_full = any(key.startswith("discriminators.0.convs.6.") for key in state)
    b1_full = any(key.startswith("discriminators.1.convs.6.") for key in state)
    b2_full = any(key.startswith("discriminators.2.convs.6.") for key in state)
    b1_combd = any(key.startswith("discriminators.1.projection_conv.") for key in state)
    if (not b0_full) and b1_combd:
        return None
    hybrid_msd = (not b0_full) and b1_full and b2_full
    full_msd = b0_full or hybrid_msd
    indices = {
        key.split(".")[1]
        for key in state
        if key.startswith("discriminators.")
    }
    num_scales = 3 if full_msd else 1
    has_mrd = False
    if len(indices) == num_scales + 5:
        version = "v3"
    elif len(indices) == num_scales + 6:
        version = "v1"
    elif len(indices) in (num_scales + 8, num_scales + 10):
        prefixes = (
            f"discriminators.{num_scales + 5}.convs.0.",
            f"discriminators.{num_scales + 5}.band_convs.0.0.",
        )
        has_stft = any(
            key.startswith(prefixes) and value.ndim == 4 and value.shape[-1] == 9
            for key, value in state.items()
        )
        if len(indices) == num_scales + 10:
            version = "v3" if has_stft else None
            has_mrd = bool(has_stft)
        else:
            version = "v3" if has_stft else "v2"
            has_mrd = bool(has_stft)
        if version is None:
            return None
    else:
        return None
    return DiscriminatorInfo(version, full_msd, has_mrd, hybrid_msd)


def resolve_discriminator_checkpoint(args, last_d, rank):
    from rvc.algorithm.discriminators import ENABLE_V3_MRD

    source = last_d or args.pretrained_d
    info = discriminator_checkpoint_info(source)
    if info is None:
        return None
    expected_has_mrd = bool(args.disc_version == "v3" and ENABLE_V3_MRD)
    expected_hybrid_msd = bool(
        args.full_msd
        and getattr(args, "sample_rate", 22000) == 32000
        and args.disc_version in ("v2", "v3")
        and not expected_has_mrd
    )
    version_matches = info.version == args.disc_version or (
        expected_hybrid_msd
        and info.hybrid_msd
        and info.version in ("v2", "v3")
    )
    if (
        version_matches
        and info.full_msd == args.full_msd
        and info.hybrid_msd == expected_hybrid_msd
        and info.has_mrd == expected_has_mrd
    ):
        return info

    if (
        not last_d
        and expected_hybrid_msd
        and info.version == "v2"
        and not info.full_msd
        and not info.hybrid_msd
        and not info.has_mrd
    ):
        if rank == 0:
            print(
                f"{os.path.basename(source)} is an upstream RVC v2 compact discriminator; "
                "transplanting b0 (MSD-0) and b1..b8 (MPD [2..37]) into hybrid OG + "
                "PQMF HiFi-GAN MSD (b0, b3..b10) and training PQMF HiFi-GAN MSD blocks b1/b2 from scratch."
            )
        return info

    if info.hybrid_msd:
        saved = "hybrid OG + PQMF HiFi-GAN MSD"
    elif info.full_msd:
        saved = "full HiFi-GAN MSD"
    else:
        saved = "compact scale discriminator"
    if expected_hybrid_msd:
        selected = "hybrid OG + PQMF HiFi-GAN MSD"
    elif args.full_msd:
        selected = "full HiFi-GAN MSD"
    else:
        selected = "compact scale discriminator"
    saved_mrd = " + MRD" if info.has_mrd else ""
    selected_mrd = " + MRD" if expected_has_mrd else ""
    message = (
        f"{os.path.basename(source)} uses {info.version} with {saved}{saved_mrd}, "
        f"but training is configured for {args.disc_version} with {selected}{selected_mrd}."
    )
    if last_d or not args.default_pretrained:
        raise ValueError(
            f"{message} Match the checkpoint's discriminator settings or start "
            "a new experiment with compatible weights."
        )
    if rank == 0:
        print(f"{message} Skipping default discriminator weights and training D from scratch.")
    args.pretrained_d = ""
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
    if "batched_grad_copy" in inspect.signature(DDP).parameters:
        options["batched_grad_copy"] = True
    if device.type == "cuda":
        options["device_ids"] = [device.index]
    model = DDP(model, **options)
    if device.type == "cuda" and dist.get_backend() == "gloo":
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

    if torch.cuda.is_available():
        device_type = "cuda"
        device_ids = list(args.gpu_ids)
        device_count = torch.cuda.device_count()
        if any(index >= device_count for index in device_ids):
            raise ValueError("--gpus must list distinct, available CUDA devices.")
    elif torch.backends.mps.is_available():
        device_type = "mps"
        device_ids = [0]
    else:
        device_type = "cpu"
        device_ids = [0]

    linux_cuda = sys.platform.startswith("linux") and device_type == "cuda"
    if args.torch_compile != "off" and not linux_cuda:
        raise ValueError("Selective torch.compile requires Linux CUDA training.")
    world_size = len(device_ids)
    if args.ddp_autotune or args.nccl_diagnostics:
        if not (linux_cuda and world_size > 1 and dist.is_nccl_available()):
            raise ValueError("DDP autotuning and NCCL diagnostics require multiple Linux CUDA GPUs with NCCL.")
    if args.nccl_diagnostics:
        enable_nccl_diagnostics()

    fresh_run = args.cleanup or not any(latest_checkpoint_pair(args.experiment_dir))
    if args.default_pretrained and (args.benchmark or fresh_run):
        from shared.tools.pretrained_selector import pretrained_selector

        args.pretrained_g, args.pretrained_d = pretrained_selector(
            args.vocoder,
            args.sample_rate,
            args.version,
            convert_pretrain=args.convert_pretrain,
        )
    if not args.benchmark and fresh_run:
        has_g = args.pretrained_g not in ("", "None")
        has_d = args.pretrained_d not in ("", "None")
        if not has_g or (not args.convert_pretrain and not has_d):
            raise ValueError(
                "Training from scratch is disabled; pretrained G and D weights are required."
            )

    if world_size > 1:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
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
    if device_type != "cuda":
        args.train_dtype = torch.float32
        args.d_train_dtype = torch.float32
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
    args.train_dtype, args.d_train_dtype, args.export_dtype, unreliable = (
        resolve_train_dtypes(
            args.configured_precision,
            cuda_available=True,
            bf16_supported=bf16_supported,
            device_names=names,
        )
    )
    if rank == 0:
        if unreliable:
            print(
                f"FP16 training is unreliable on {', '.join(unreliable)}, so this run trains in FP32."
            )
        elif args.configured_precision == "fp16_bf16" and not bf16_supported:
            print(
                "BF16 is not supported on this GPU, so fp16_bf16 falls back to guarded FP16 for both G and D."
            )
        elif args.configured_precision in ("fp32_bf16", "bf16") and not bf16_supported:
            print(
                f"BF16 is not supported on this GPU, so {args.configured_precision} falls back to FP32."
            )
    args.reduce_dtype = ddp_reduce_dtype(args, device_ids, capabilities=capabilities)


def run(rank, world_size, args, config, device_type, device_ids, score=None):
    faulthandler.enable()
    if world_size > 1:
        threads = 1 if device_type == "cuda" else max(1, available_cpu_count() // world_size)
        torch.set_num_threads(threads)
    device_id = device_ids[rank]
    if device_type == "cuda":
        torch.cuda.set_device(device_id)
        device = torch.device("cuda", device_id)
        configure_cuda(args)
        import shared.zluda
    else:
        device = torch.device(device_type)
    if world_size > 1:
        backend = "gloo" if sys.platform == "win32" or device_type != "cuda" else "nccl"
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
        from rvc.algorithm.discriminators import ENABLE_V3_MRD

        self.use_combd = bool(
            config.data.sample_rate == 32000
            and args.full_msd
            and args.vocoder == "HiFi-GAN"
            and args.disc_version == "v3"
            and ENABLE_V3_MRD
        )
        self.log_interval = int(config.train.log_interval)
        if self.log_interval < 1:
            raise ValueError("train.log_interval must be at least 1")
        self.g_dtype = args.train_dtype
        d_dtype = getattr(args, "d_train_dtype", None)
        self.d_dtype = args.train_dtype if d_dtype is None else d_dtype
        self.use_amp_g = device.type == "cuda" and self.g_dtype in (
            torch.bfloat16,
            torch.float16,
        )
        self.use_amp_d = device.type == "cuda" and self.d_dtype in (
            torch.bfloat16,
            torch.float16,
        )
        self.use_amp = self.use_amp_g or self.use_amp_d
        self.cache_in_gpu = device.type == "cuda" and getattr(args, "cache_data_in_gpu", False)
        self.grad_accum_steps = max(1, int(getattr(args, "grad_accum_steps", 1)))
        self.cuda_graphs = getattr(args, "cuda_graphs", False)
        self.decoder_cuda_graphs = (
            self.cuda_graphs
            and self.grad_accum_steps == 1
            and getattr(args, "torch_compile", "off") in ("decoder", "both")
        )
        self.workers = max(1, min(4, available_cpu_count() // world_size))
        self.defer_spec = False
        self.input_stream = None
        self.pending_rng = None
        self._micro_batches = []
        self.global_step = 0
        self.loss_sums = torch.zeros(6, device=device, dtype=torch.float32)
        self.batch_count = torch.zeros(1, device=device, dtype=torch.float32)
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
        self._disc_jitter_rng = torch.Generator(device="cpu")
        self._disc_jitter_rng.manual_seed(int(config.train.seed) + int(rank))
        self._last_nyquist_mirror = None
        self._mrd_freq_weights_cache = None
        self.log1p_mrd_warmup_start = None
        self.scratch_pqmf_warmup_start = None
        self._transplanted_hybrid_og_d = False
        self.finetune_clean_losses = False
        self.speaker_cond_boost_start = None
        self.speaker_cond_boost_peak = None
        self.cond_layer_boost_start = None
        self.cond_layer_boost_peak = None
        self.cond_layer_boost_steps = None
        self._pretrained_emb_g_candidates = None

    def _apply_lr_overrides(self):
        if self.args.learning_rate is not None:
            new_g_initial = self.args.learning_rate * g_lr_coeff
            for group in self.optim_g.param_groups:
                old_initial = group["initial_lr"]
                scale = new_g_initial / old_initial if old_initial > 0 else 1.0
                group["initial_lr"] = new_g_initial
                group["lr"] = group["lr"] * scale
            if self.args.d_lr_ratio is None:
                default_d_ratio = float(
                    getattr(self.config.train, "d_lr_ratio", d_lr_coeff)
                )
                new_d_initial = self.args.learning_rate * default_d_ratio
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
        if (
            resolve_lr_schedule(
                self.args,
                last_g=last_g,
                saved_schedule=extra.get("lr_schedule"),
            )
            == "cosine"
        ):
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
        def timestamp():
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            if self.world_size > 1:
                dist.barrier()
            return time.perf_counter()

        warmup = BENCHMARK_WARMUP
        steps = self.args.total_steps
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
                if stepped and self.global_step == warmup + steps:
                    elapsed = timestamp() - start
                    if self.rank == 0:
                        print(
                            f"Benchmark | {clips} clips in {elapsed:.2f} s | "
                            f"{clips / elapsed:.2f} clips/s | {steps / elapsed:.2f} steps/s"
                        )
                    return clips / elapsed
            epoch += 1

    def summary(self, epoch, start_batch, last_g):
        args, data = self.args, self.config.data
        device = f"GPU {args.gpus}" if self.device.type == "cuda" else self.device.type.upper()
        rows = self.config.model.spk_embed_dim
        speakers = len(self.dataset.speaker_ids) if self.dataset is not None else rows
        speaker_summary = f"{speakers} speaker{'' if speakers == 1 else 's'}"
        batch_summary = (
            f"batch {args.batch_size}/GPU"
            if self.world_size > 1
            else f"batch {args.batch_size}"
        )
        parts = [
            args.model_name,
            f"{data.sample_rate} Hz",
            speaker_summary,
            device,
            batch_summary,
        ]
        if args.benchmark:
            parts.append(f"{BENCHMARK_WARMUP} warmup + {args.total_steps} timed steps")
        else:
            parts.append(
                f"{args.total_steps} steps (saving every {args.save_every_steps})"
            )
        if last_g:
            parts.append(f"resuming from step {self.global_step}")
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
        self.dataset = TextAudioLoaderMultiNSFsid(
            data, compute_spec=not self.defer_spec
        )
        self.collate = TextAudioCollateMultiNSFsid(
            defer_spec=self.defer_spec,
            filter_length=data.filter_length,
            hop_length=data.hop_length,
            pad_to_frames=self.args.pad_to_frames,
            max_frames=max_frames or None,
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
                persistent_workers=True,
                prefetch_factor=max(2, 8 // self.world_size),
            )

    def build_models(self, last_g, last_d=None):
        from rvc.algorithm.discriminators import MultiPeriodDiscriminator
        from rvc.algorithm.synthesizers import Synthesizer

        config, args = self.config, self.args
        if getattr(args, "convert_pretrain", False) and not last_d:
            args.pretrained_d = ""
        resolve_discriminator_checkpoint(args, last_d, self.rank)
        saved_clean_losses = None
        if last_g:
            ckpt = torch.load(last_g, map_location="cpu", weights_only=True)
            spk_dim = ckpt["model"]["emb_g.weight"].shape[0]
            saved_clean_losses = ckpt.get("finetune_clean_losses")
            del ckpt
        else:
            spk_dim = int(read_model_info(args).get("speakers_id", config.model.spk_embed_dim))

        if self.dataset is not None:
            required = max(self.dataset.speaker_ids, default=-1) + 1
            spk_dim = max(spk_dim, required)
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
            combd_projections=self.use_combd,
        )
        if (
            args.vocoder == "HiFi-GAN"
            and not last_g
            and (
                args.pretrained_g in ("", "None")
                or getattr(args, "convert_pretrain", False)
            )
        ):
            torch.nn.init.constant_(net_g.dec.m_source.l_linear.weight, -0.8)
        if spk_dim < config.model.spk_embed_dim:
            net_g.emb_g = torch.nn.Embedding.from_pretrained(
                net_g.emb_g.weight[:spk_dim].detach().clone(), freeze=False
            )
            config.model.spk_embed_dim = spk_dim
        self.finetune_clean_losses = is_single_speaker_pretrained_finetune(
            args,
            config.model.spk_embed_dim,
            last_g=last_g,
            saved_flag=saved_clean_losses,
        )
        net_g = net_g.to(self.device)
        net_d = MultiPeriodDiscriminator(
            checkpointing=args.checkpointing,
            version=args.disc_version,
            full_msd=args.full_msd,
            sample_rate=config.data.sample_rate,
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
                skip_log1p=self.finetune_clean_losses,
                skip_combd_inter=self.finetune_clean_losses,
            )

        if bf16_adamw and args.train_dtype == torch.bfloat16:
            from rvc.train.anyprecision_optimizer import AnyPrecisionAdamW

            optimizer = AnyPrecisionAdamW
            options = {}
        else:
            optimizer = torch.optim.AdamW
            options = {"fused": self.device.type == "cuda"}
        base_lr, d_ratio = resolve_default_learning_rates(config, args, last_g=last_g)
        adam_eps = float(config.train.eps)
        split_speaker_cond = bool(
            args.speaker_cond_lr_boost and config.model.spk_embed_dim > 1
        )
        self.optim_g = optimizer(
            build_optimizer_param_groups(
                net_g,
                split_speaker_cond=split_speaker_cond,
            ),
            base_lr * g_lr_coeff,
            betas=config.train.betas,
            eps=adam_eps,
            **options,
        )
        split_finetune_mrd = bool(
            self.finetune_clean_losses and int(getattr(net_d, "num_mrd", 0)) > 0
        )
        self.optim_d = optimizer(
            build_optimizer_param_groups(
                net_d,
                split_finetune_mrd=split_finetune_mrd,
            ),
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

        self._apply_clean_finetune_grad_flags(net_g, net_d)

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
        self.freeze_discriminator = self.device.type == "cuda" or self.world_size > 1
        self.net_d_for_generator = (
            net_d.module if self.freeze_discriminator and hasattr(net_d, "module") else net_d
        )

        self.scaler_d = torch.amp.GradScaler(
            init_scale=FP16_D_INIT_SCALE,
            enabled=(self.device.type == "cuda" and self.d_dtype == torch.float16),
        )
        self.scaler_g = torch.amp.GradScaler(
            init_scale=FP16_G_INIT_SCALE,
            enabled=(self.device.type == "cuda" and self.g_dtype == torch.float16),
        )
        self.scaler = self.scaler_g

    def restore(self, last_g, last_d):
        if last_g or last_d:
            try:
                if not (last_g and last_d):
                    raise FileNotFoundError(
                        "resuming needs a G_*.pth and a D_*.pth checkpoint with the same suffix"
                    )
                reset = self.args.reset_optimizer
                _, _, _, _, d_scaler_dict, d_extra = load_checkpoint(
                    last_d, self.net_d, self.optim_d, reset_state=reset
                )
                _, _, _, epoch, g_scaler_dict, extra = load_checkpoint(
                    last_g, self.net_g, self.optim_g, reset_state=reset
                )
            except Exception as e:
                print(f"Could not resume from the checkpoints in {self.args.experiment_dir}: {e}")
                print("Fix or remove them, or enable cleanup to start over from the pretrained models.")
                sys.exit(1)
            if not reset:
                d_loaded = self._restore_grad_scaler(
                    self.scaler_d, d_scaler_dict, "D", FP16_D_INIT_SCALE
                )
                g_loaded = self._restore_grad_scaler(
                    self.scaler_g, g_scaler_dict, "G", FP16_G_INIT_SCALE
                )
                if not g_loaded and d_loaded:
                    self._restore_grad_scaler(
                        self.scaler_g, d_scaler_dict, "G", FP16_G_INIT_SCALE
                    )
            step = extra.get("step")
            if d_extra.get("step") not in (None, step):
                print(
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
            self.finetune_clean_losses = is_single_speaker_pretrained_finetune(
                self.args,
                self.config.model.spk_embed_dim,
                last_g=last_g,
                saved_flag=extra.get("finetune_clean_losses"),
            )
            self._apply_clean_finetune_grad_flags()
            num_log1p = int(getattr(self.discriminator(), "num_log1p_mrd", 0))
            if num_log1p > 0:
                if d_extra.get("_appended_log1p_mrd"):
                    self.log1p_mrd_warmup_start = self.global_step
                    if self.rank == 0:
                        print(
                            f"Appended {num_log1p} log1p Multi-Band MRD branches to D; "
                            f"warming up G weight 0 -> {LOG1P_MRD_G_WEIGHT:g} over "
                            f"{LOG1P_MRD_G_WARMUP_STEPS} steps "
                            f"(steps {self.global_step}..{self.global_step + LOG1P_MRD_G_WARMUP_STEPS})."
                        )
                else:
                    saved_start = d_extra.get("log1p_mrd_warmup_start")
                    self.log1p_mrd_warmup_start = (
                        int(saved_start) if saved_start is not None else None
                    )
            saved_pqmf_start = d_extra.get("scratch_pqmf_warmup_start")
            self.scratch_pqmf_warmup_start = (
                int(saved_pqmf_start) if saved_pqmf_start is not None else None
            )
            split_cond = bool(
                getattr(self.args, "speaker_cond_lr_boost", False)
                and self.config.model.spk_embed_dim > 1
            )
            convert = bool(getattr(self.args, "convert_pretrain", False))
            if split_cond and not convert:
                saved_boost_start = extra.get("speaker_cond_boost_start")
                if saved_boost_start is not None:
                    self.speaker_cond_boost_start = int(saved_boost_start)
                    saved_peak = extra.get("speaker_cond_boost_peak")
                    self.speaker_cond_boost_peak = (
                        float(saved_peak)
                        if saved_peak is not None
                        else SPEAKER_COND_BOOST_MAX
                    )
                elif self.global_step >= SPEAKER_COND_BOOST_STEPS:
                    self.speaker_cond_boost_start = self.global_step
                    self.speaker_cond_boost_peak = RESUME_SPEAKER_COND_BOOST_MAX
                    if self.rank == 0:
                        print(
                            "Resuming multi-speaker run with --speaker-cond-lr-boost "
                            "(without --convert-pretrain): boosting speaker conditioning "
                            f"layers {self.speaker_cond_boost_peak:g}x -> 1x over "
                            f"{SPEAKER_COND_BOOST_STEPS} steps "
                            f"(steps {self.global_step}.."
                            f"{self.global_step + SPEAKER_COND_BOOST_STEPS})."
                        )
                else:
                    self.speaker_cond_boost_start = 0
                    self.speaker_cond_boost_peak = SPEAKER_COND_BOOST_MAX

                saved_cl_start = extra.get("cond_layer_boost_start")
                if saved_cl_start is not None:
                    self.cond_layer_boost_start = int(saved_cl_start)
                    saved_cl_peak = extra.get("cond_layer_boost_peak")
                    self.cond_layer_boost_peak = (
                        float(saved_cl_peak)
                        if saved_cl_peak is not None
                        else SPEAKER_COND_BOOST_MAX
                    )
                    saved_cl_steps = extra.get("cond_layer_boost_steps")
                    self.cond_layer_boost_steps = (
                        int(saved_cl_steps)
                        if saved_cl_steps is not None
                        else SPEAKER_COND_BOOST_STEPS
                    )
                elif saved_boost_start is None and self.global_step >= SPEAKER_COND_BOOST_STEPS:
                    self.cond_layer_boost_start = self.global_step
                    self.cond_layer_boost_peak = RESUME_SPEAKER_COND_BOOST_MAX
                    self.cond_layer_boost_steps = SPEAKER_COND_BOOST_STEPS
                elif (
                    self.global_step
                    >= self.speaker_cond_boost_start + SPEAKER_COND_BOOST_STEPS
                ):
                    self.cond_layer_boost_start = self.global_step
                    self.cond_layer_boost_peak = RESUME_COND_LAYER_BOOST_MAX
                    self.cond_layer_boost_steps = RESUME_COND_LAYER_BOOST_STEPS
                    if self.rank == 0:
                        print(
                            "Resuming multi-speaker run with --speaker-cond-lr-boost: "
                            "boosting flow/enc_q cond_layer "
                            f"{self.cond_layer_boost_peak:g}x -> "
                            f"{SPEAKER_COND_LAYER_BOOST_MIN:g}x over "
                            f"{self.cond_layer_boost_steps} steps "
                            f"(steps {self.global_step}.."
                            f"{self.global_step + self.cond_layer_boost_steps}) "
                            "while keeping dec.cond at 1x."
                        )
                else:
                    self.cond_layer_boost_start = self.speaker_cond_boost_start
                    self.cond_layer_boost_peak = self.speaker_cond_boost_peak
                    self.cond_layer_boost_steps = SPEAKER_COND_BOOST_STEPS
            self._disc_jitter_rng.manual_seed(
                int(self.config.train.seed)
                + int(self.rank)
                + int(self.global_step) * 1009
            )
            self.pending_rng = extra.get("rng")
            return epoch, int(start_batch), extra

        convert = bool(getattr(self.args, "convert_pretrain", False))
        self.load_pretrained(
            self.net_g,
            self.args.pretrained_g,
            "G",
            match_speakers=True,
            convert_pretrain=convert,
        )
        if (
            not convert
            and self.config.model.spk_embed_dim == 1
            and self._pretrained_emb_g_candidates is not None
        ):
            self.match_target_speaker_embedding()
        d_loaded_complete = False
        self._transplanted_hybrid_og_d = False
        if not convert:
            d_loaded_complete = bool(
                self.load_pretrained(self.net_d, self.args.pretrained_d, "D")
            )
        if self._transplanted_hybrid_og_d:
            self.scratch_pqmf_warmup_start = 0
        else:
            self.scratch_pqmf_warmup_start = None
        if int(getattr(self.discriminator(), "num_log1p_mrd", 0)) > 0:
            if d_loaded_complete:
                self.log1p_mrd_warmup_start = None
            else:
                self.log1p_mrd_warmup_start = 0
        if (
            not convert
            and getattr(self.args, "speaker_cond_lr_boost", False)
            and self.config.model.spk_embed_dim > 1
        ):
            self.speaker_cond_boost_start = 0
            self.speaker_cond_boost_peak = SPEAKER_COND_BOOST_MAX
            self.cond_layer_boost_start = 0
            self.cond_layer_boost_peak = SPEAKER_COND_BOOST_MAX
            self.cond_layer_boost_steps = SPEAKER_COND_BOOST_STEPS
        return 1, 0, {}

    def _restore_grad_scaler(self, scaler, state_dict, label, init_scale):
        if not scaler.is_enabled() or not state_dict:
            return False
        try:
            scale = float(state_dict["scale"])
            growth_factor = float(state_dict["growth_factor"])
            backoff_factor = float(state_dict["backoff_factor"])
            growth_interval = int(state_dict["growth_interval"])
            growth_tracker = int(state_dict["_growth_tracker"])
        except (KeyError, TypeError, ValueError):
            if self.rank == 0:
                print(
                    f"Ignoring malformed FP16 scaler state for {label}; "
                    f"restarting scale at {init_scale:g}."
                )
            return False
        if (
            not math.isfinite(scale)
            or scale <= 0.0
            or not math.isfinite(growth_factor)
            or growth_factor <= 1.0
            or not math.isfinite(backoff_factor)
            or not (0.0 < backoff_factor < 1.0)
            or growth_interval < 1
            or growth_tracker < 0
        ):
            if self.rank == 0:
                print(
                    f"Ignoring invalid FP16 scaler state for {label} (scale={scale:g}); "
                    f"restarting scale at {init_scale:g}."
                )
            return False
        clamped_scale = min(max(scale, FP16_MIN_SCALE), FP16_MAX_SCALE)
        if clamped_scale != scale and self.rank == 0:
            print(
                f"Clamping restored FP16 scaler for {label} from {scale:g} to {clamped_scale:g}."
            )
        scaler.load_state_dict(
            {
                "scale": clamped_scale,
                "growth_factor": growth_factor,
                "backoff_factor": backoff_factor,
                "growth_interval": growth_interval,
                "_growth_tracker": growth_tracker,
            }
        )
        return True

    def rng_state(self):
        state = {"cpu": torch.get_rng_state()}
        if self.device.type == "cuda":
            state["cuda"] = torch.cuda.get_rng_state(self.device)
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

    def load_pretrained(
        self, net, path, label, match_speakers=False, convert_pretrain=False
    ):
        if path in ("", "None"):
            return False
        target = net.module if hasattr(net, "module") else net
        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=True)["model"]
            if convert_pretrain:
                ckpt = replace_keys_in_dict(
                    replace_keys_in_dict(
                        ckpt, ".weight_v", ".parametrizations.weight.original1"
                    ),
                    ".weight_g",
                    ".parametrizations.weight.original0",
                )
                merged = target.state_dict()
                loaded_count = 0
                reset_count = 0
                missing = []
                mismatched = []
                for key, target_tensor in merged.items():
                    if key.startswith(CONVERT_PRETRAIN_RESET_PREFIXES):
                        reset_count += 1
                        continue
                    if key not in ckpt:
                        missing.append(key)
                        continue
                    saved_tensor = ckpt[key]
                    if saved_tensor.shape != target_tensor.shape:
                        mismatched.append(
                            f"{key}: saved {tuple(saved_tensor.shape)} != expected {tuple(target_tensor.shape)}"
                        )
                        continue
                    merged[key] = saved_tensor.to(
                        device=target_tensor.device, dtype=target_tensor.dtype
                    )
                    loaded_count += 1
                if missing or mismatched:
                    details = []
                    if missing:
                        details.append(f"missing: {', '.join(missing[:5])}")
                    if mismatched:
                        details.append(f"shape mismatch: {', '.join(mismatched[:5])}")
                    raise ValueError(
                        f"Cannot convert pretrained {label} '{path}' ({'; '.join(details)})."
                    )
                target.load_state_dict(merged, strict=True)
                if getattr(self, "rank", 0) == 0:
                    print(
                        f"Convert Pretrain: loaded {loaded_count} finetuneable {label} tensors "
                        f"(enc_p, flow, enc_q.enc, enc_q.proj) from {os.path.basename(path)}; "
                        f"left {reset_count} {label} tensors (enc_q.pre, dec, emb_g), D, "
                        "optimizers, and GradScalers from scratch."
                    )
                del ckpt, merged
                return True
            if match_speakers:
                self._pretrained_emb_g_candidates = None
                if "emb_g.weight" not in ckpt:
                    raise KeyError("The pretrained generator has no speaker embedding.")
                saved = ckpt["emb_g.weight"]
                fresh = target.emb_g.weight.detach().cpu().clone()
                if saved.ndim != 2 or saved.shape[1] != fresh.shape[1]:
                    raise ValueError(
                        f"Incompatible pretrained speaker embedding {tuple(saved.shape)} "
                        f"for {tuple(fresh.shape)}."
                    )
                if fresh.shape[0] == 1 and saved.shape[0] > 0:
                    saved_f = saved.detach().float()
                    row_norms = saved_f.norm(dim=1)
                    valid_mask = torch.isfinite(saved_f).all(dim=1) & (row_norms > 1e-6)
                    if valid_mask.any():
                        valid_rows = saved_f[valid_mask]
                        valid_norms = row_norms[valid_mask]
                        if valid_rows.shape[0] > 1:
                            self._pretrained_emb_g_candidates = valid_rows.clone()
                        dc_w = ckpt.get("dec.cond.weight")
                        if dc_w is None:
                            dec_cond = getattr(getattr(target, "dec", None), "cond", None)
                            if dec_cond is not None and hasattr(dec_cond, "weight"):
                                dc_w = dec_cond.weight.detach().cpu()
                        if valid_rows.shape[0] == 1:
                            chosen = valid_rows[0]
                        else:
                            chosen = _activation_matched_speaker_vector(
                                valid_rows.mean(dim=0),
                                valid_rows,
                                dec_cond_weight=dc_w,
                            )
                            if chosen is None:
                                med_norm = valid_norms.median()
                                best_pos = int(
                                    (valid_norms - med_norm).abs().argmin().item()
                                )
                                chosen = valid_rows[best_pos]
                        fresh = chosen.unsqueeze(0).to(dtype=fresh.dtype)
                ckpt["emb_g.weight"] = fresh
            if label == "G":
                target_state = target.state_dict()
                combd_keys = [k for k in target_state if "combd_projs" in k]
                if combd_keys:
                    missing_combd = [k for k in combd_keys if k not in ckpt]
                    if missing_combd:
                        for key in missing_combd:
                            ckpt[key] = target_state[key].detach().cpu().clone()
                        if getattr(self, "rank", 0) == 0:
                            print(
                                f"Initialized {len(missing_combd)} training-only CoMBD projection "
                                f"tensors from scratch for {os.path.basename(path)}."
                            )
                else:
                    for key in [k for k in ckpt if "combd_projs" in k]:
                        del ckpt[key]
            appended_log1p = False
            if label == "D":
                if getattr(target, "hybrid_msd", False):
                    b0_full = any(k.startswith("discriminators.0.convs.6.") for k in ckpt)
                    b1_full = any(k.startswith("discriminators.1.convs.6.") for k in ckpt)
                    indices = {
                        k.split(".")[1] for k in ckpt if k.startswith("discriminators.")
                    }
                    if (not b0_full) and (not b1_full) and len(indices) == 9:
                        ckpt_norm = replace_keys_in_dict(
                            replace_keys_in_dict(
                                ckpt, ".weight_v", ".parametrizations.weight.original1"
                            ),
                            ".weight_g",
                            ".parametrizations.weight.original0",
                        )
                        merged = target.state_dict()
                        loaded_count = 0
                        scratch_count = 0
                        for key, target_tensor in merged.items():
                            if not key.startswith("discriminators."):
                                continue
                            parts = key.split(".", 2)
                            dst_idx = int(parts[1])
                            rest = parts[2]
                            if dst_idx in (1, 2):
                                scratch_count += 1
                                continue
                            src_idx = 0 if dst_idx == 0 else dst_idx - 2
                            src_key = f"discriminators.{src_idx}.{rest}"
                            if src_key not in ckpt_norm:
                                raise KeyError(
                                    f"Missing OG discriminator key '{src_key}' for hybrid target '{key}'."
                                )
                            src_tensor = ckpt_norm[src_key]
                            if src_tensor.shape != target_tensor.shape:
                                raise ValueError(
                                    f"Shape mismatch transplanting '{src_key}' {tuple(src_tensor.shape)} "
                                    f"into '{key}' {tuple(target_tensor.shape)}."
                                )
                            merged[key] = src_tensor.to(
                                device=target_tensor.device, dtype=target_tensor.dtype
                            )
                            loaded_count += 1
                        target.load_state_dict(merged, strict=True)
                        self._transplanted_hybrid_og_d = True
                        if getattr(self, "rank", 0) == 0:
                            print(
                                f"Hybrid OG transplant: loaded {loaded_count} tensors "
                                "(b0 compact MSD-0 + b3..b10 MPD [2..37]) from "
                                f"{os.path.basename(path)}; left {scratch_count} tensors "
                                "(PQMF HiFi-GAN MSD blocks b1/b2) from scratch "
                                f"with 0->1 G-loss warmup over {SCRATCH_PQMF_G_WARMUP_STEPS} steps."
                            )
                        del ckpt, ckpt_norm, merged
                        return False
                appended_log1p = bool(_extend_appended_discriminators(ckpt, target))
                if appended_log1p and getattr(self, "rank", 0) == 0:
                    print(
                        f"Initialized {target.num_log1p_mrd} appended log1p Multi-Band MRD "
                        f"branches from scratch for {os.path.basename(path)}."
                    )
            target.load_state_dict(ckpt)
            del ckpt
            return not appended_log1p
        except Exception as e:
            print(
                "The parameters of the pretrain model such as the sample rate or architecture do not match the selected model."
            )
            print(e)
            sys.exit(1)

    def _sample_speaker_match_batch(self, max_clips=SPEAKER_MATCH_CLIPS):
        dataset = getattr(self, "dataset", None)
        collate = getattr(self, "collate", None)
        if dataset is None or collate is None or len(dataset) == 0:
            return None
        n_total = len(dataset)
        scan_limit = min(n_total, max(max_clips * 8, 32))
        if scan_limit == n_total:
            indices = list(range(n_total))
        else:
            indices = [
                int(round(i * (n_total - 1) / (scan_limit - 1)))
                for i in range(scan_limit)
            ]
        min_samples = int(self.config.train.segment_size)
        voiced_items = []
        fallback_items = []
        for idx in indices:
            try:
                item = dataset[idx]
            except Exception:
                continue
            wav = item[1]
            if wav.size(-1) < min_samples:
                continue
            if float(wav.abs().max().item()) >= 1e-3:
                voiced_items.append(item)
                if len(voiced_items) >= max_clips:
                    break
            elif len(fallback_items) < max_clips:
                fallback_items.append(item)
        chosen = voiced_items if voiced_items else fallback_items
        if not chosen:
            return None
        return collate(chosen)

    def match_target_speaker_embedding(self):
        candidates = getattr(self, "_pretrained_emb_g_candidates", None)
        if candidates is None or candidates.ndim != 2 or candidates.shape[0] <= 1:
            self._pretrained_emb_g_candidates = None
            return False
        gen = self.generator()
        matched = False
        was_training = gen.training
        try:
            if self.rank == 0:
                batch = self._sample_speaker_match_batch(SPEAKER_MATCH_CLIPS)
                if batch is not None:
                    t0 = time.perf_counter()
                    (
                        phone,
                        phone_lengths,
                        pitch,
                        pitchf,
                        spec,
                        spec_lengths,
                        wave,
                        _,
                        _,
                    ) = [tensor.to(self.device) for tensor in batch]
                    hop = int(self.config.data.hop_length)
                    seg_frames = int(self.segment_frames)
                    seg_size = int(self.config.train.segment_size)
                    ctx = int(getattr(gen, "context_frames", 0))
                    bsz = int(phone.size(0))

                    ids = torch.zeros(bsz, dtype=torch.long, device=self.device)
                    for b in range(bsz):
                        valid_frames = int(spec_lengths[b].item())
                        max_start = max(0, valid_frames - seg_frames)
                        if max_start > 0:
                            w_valid = wave[b : b + 1, :, : valid_frames * hop].float().pow(2)
                            if w_valid.size(-1) >= seg_size:
                                energies = torch.nn.functional.avg_pool1d(
                                    w_valid, kernel_size=seg_size, stride=hop
                                )[0, 0]
                                ids[b] = int(energies[: max_start + 1].argmax().item())

                    wave_seg = commons.slice_segments(
                        wave, ids * hop, seg_size, dim=3
                    )
                    if not self.args.multiscale_mel_loss:
                        spec = self.prepare_spec(spec, spec_lengths)

                    gen.eval()
                    with (
                        torch.no_grad(),
                        torch.compiler.set_stance("force_eager")
                        if hasattr(torch.compiler, "set_stance")
                        else nullcontext(),
                        self.autocast(),
                    ):
                        m_p, _, _ = gen.enc_p(
                            phone, pitch if gen.use_f0 else None, phone_lengths
                        )
                        offsets = torch.arange(
                            -ctx, seg_frames + ctx, device=self.device
                        )
                        max_idx = (spec_lengths[:, None] - 1).clamp_min(0)
                        index = (ids[:, None] + offsets).abs()
                        index = torch.minimum(
                            index, (2 * max_idx - index).clamp_min(0)
                        ).clamp(min=0)
                        index = torch.minimum(index, max_idx)
                        m_p_ctx = m_p.gather(
                            2, index[:, None, :].expand(-1, m_p.size(1), -1)
                        )
                        x_mask_ctx = torch.ones(
                            (bsz, 1, m_p_ctx.size(2)),
                            device=self.device,
                            dtype=m_p_ctx.dtype,
                        )
                        pitchf_ctx = (
                            pitchf.gather(1, index) if gen.use_f0 else None
                        )

                        def score_vec(g_vec, sub_n=None):
                            n = bsz if sub_n is None else min(bsz, sub_n)
                            g = (
                                g_vec.to(device=self.device, dtype=m_p_ctx.dtype)
                                .view(1, -1, 1)
                                .expand(n, -1, 1)
                            )
                            z = (
                                gen.flow(
                                    m_p_ctx[:n], x_mask_ctx[:n], g=g, reverse=True
                                )
                                * x_mask_ctx[:n]
                            )
                            if gen.use_f0:
                                y_hat = gen.dec.forward(z, pitchf_ctx[:n], g=g)
                            else:
                                y_hat = gen.dec.forward(z, g=g)
                            if ctx > 0:
                                trim = ctx * hop
                                y_hat = y_hat[..., trim:-trim].contiguous()
                            return float(
                                self.mel_loss(
                                    wave_seg[:n], y_hat, spec[:n], ids[:n]
                                ).item()
                            )

                        n_cand = int(candidates.shape[0])
                        if (
                            n_cand > SPEAKER_MATCH_COARSE_THRESHOLD
                            and bsz > 2
                        ):
                            coarse_losses = torch.tensor(
                                [score_vec(candidates[i], sub_n=2) for i in range(n_cand)],
                                dtype=torch.float32,
                            )
                            coarse_k = min(SPEAKER_MATCH_COARSE_TOP_N, n_cand)
                            cand_idx = torch.topk(
                                coarse_losses, k=coarse_k, largest=False
                            ).indices
                        else:
                            cand_idx = torch.arange(n_cand, dtype=torch.long)

                        scored_losses = torch.tensor(
                            [score_vec(candidates[int(i)]) for i in cand_idx],
                            dtype=torch.float32,
                        )
                        act_mean_vec = (
                            gen.emb_g.weight.detach()[0].float().cpu().clone()
                        )
                        loss_mean = score_vec(act_mean_vec)

                        top_k = min(SPEAKER_MATCH_TOP_K, int(cand_idx.numel()))
                        tk_vals, tk_pos = torch.topk(
                            scored_losses, k=top_k, largest=False
                        )
                        tk_sids = cand_idx[tk_pos]
                        loss_top1 = float(tk_vals[0].item())
                        top1_vec = candidates[int(tk_sids[0])]

                        temp = max(float(scored_losses.std().item() * 0.25), 1e-4)
                        wts = torch.softmax(-(tk_vals - tk_vals[0]) / temp, dim=0)
                        blend_raw = (candidates[tk_sids] * wts.unsqueeze(1)).sum(dim=0)

                        dec_cond = getattr(getattr(gen, "dec", None), "cond", None)
                        dc_w = (
                            dec_cond.weight.detach().float().cpu()
                            if dec_cond is not None and hasattr(dec_cond, "weight")
                            else None
                        )
                        target_dc_norm = None
                        if dc_w is not None:
                            dc_2d = dc_w.squeeze(-1) if dc_w.ndim == 3 else dc_w
                            if dc_2d.ndim == 2 and dc_2d.shape[1] == candidates.shape[1]:
                                tk_dc = (candidates[tk_sids] @ dc_2d.T).norm(dim=1)
                                target_dc_norm = float((tk_dc * wts).sum().item())
                        max_tk_norm = float(candidates[tk_sids].norm(dim=1).max().item())
                        blend_vec = _activation_matched_speaker_vector(
                            blend_raw,
                            candidates,
                            dec_cond_weight=dc_w,
                            target_dc_norm=target_dc_norm,
                            max_norm=max_tk_norm,
                        )
                        loss_blend = (
                            score_vec(blend_vec)
                            if blend_vec is not None
                            else float("inf")
                        )

                        chosen_vec = act_mean_vec
                        chosen_desc = "activation-matched mean"
                        chosen_loss = loss_mean
                        if (
                            blend_vec is not None
                            and math.isfinite(loss_blend)
                            and loss_blend <= loss_top1 * SPEAKER_MATCH_BLEND_TOLERANCE
                            and loss_blend < loss_mean
                        ):
                            chosen_vec = blend_vec
                            chosen_loss = loss_blend
                            chosen_desc = (
                                f"top-{top_k} blend "
                                f"{[int(s) for s in tk_sids.tolist()]} "
                                f"(w={[round(float(w), 2) for w in wts.tolist()]})"
                            )
                            matched = True
                        elif math.isfinite(loss_top1) and loss_top1 < loss_mean:
                            chosen_vec = top1_vec
                            chosen_loss = loss_top1
                            chosen_desc = f"speaker #{int(tk_sids[0])}"
                            matched = True

                        gen.emb_g.weight.data[0].copy_(
                            chosen_vec.to(
                                device=gen.emb_g.weight.device,
                                dtype=gen.emb_g.weight.dtype,
                            )
                        )
            if self.world_size > 1:
                dist.broadcast(gen.emb_g.weight.data, src=0)
        except Exception:
            pass
        finally:
            gen.train(was_training)
            self._pretrained_emb_g_candidates = None
        return matched

    def autocast(self):
        return torch.amp.autocast(
            device_type="cuda", enabled=self.use_amp_g, dtype=self.g_dtype
        )

    def autocast_d(self):
        return torch.amp.autocast(
            device_type="cuda", enabled=self.use_amp_d, dtype=self.d_dtype
        )

    def batches(self):
        if not self.cache_in_gpu:
            pending_events = []
            for batch in self.loader:
                frame_count_cpu = float(batch[5].sum().item())
                if self.input_stream is None:
                    yield [tensor.to(self.device) for tensor in batch], frame_count_cpu
                    continue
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
        convert_pretrain = bool(getattr(self.args, "convert_pretrain", False))
        cond_boost_start = (
            0
            if self.speaker_cond_boost_start is None
            else self.speaker_cond_boost_start
        )
        cond_boost_max = self.speaker_cond_boost_peak
        cond_layer_boost_start = (
            0
            if self.cond_layer_boost_start is None
            else self.cond_layer_boost_start
        )
        cond_layer_boost_max = self.cond_layer_boost_peak
        cond_layer_boost_steps = self.cond_layer_boost_steps
        for optimizer in (self.optim_g, self.optim_d):
            for group in optimizer.param_groups:
                boost = speaker_cond_lr_multiplier(
                    step,
                    group.get("lr_role"),
                    convert_pretrain=convert_pretrain,
                    cond_boost_start=cond_boost_start,
                    cond_boost_max=cond_boost_max,
                    cond_layer_boost_start=cond_layer_boost_start,
                    cond_layer_boost_max=cond_layer_boost_max,
                    cond_layer_boost_steps=cond_layer_boost_steps,
                )
                group["lr"] = group["initial_lr"] * factor * boost

    def _grads_finite(self, norm):
        if not isinstance(norm, torch.Tensor):
            return math.isfinite(norm)
        finite = torch.isfinite(norm)
        if self.world_size > 1:
            flag = finite.to(dtype=torch.int32)
            if dist.get_backend() == "gloo" and flag.is_cuda:
                flag = flag.cpu()
            dist.all_reduce(flag, op=dist.ReduceOp.MIN)
            return bool(flag.item())
        return bool(finite.item())

    def finish_optimizer_step(
        self,
        optimizer,
        net,
        log_grad_norm,
        update_scaler,
        before_step=None,
        before_clip=None,
        label="model",
        scaler=None,
    ):
        scaler = self.scaler if scaler is None else scaler
        norm = None
        clip_norm = self.args.grad_clip_norm
        scaler_enabled = scaler.is_enabled()
        check_finite = not scaler_enabled and not self.args.benchmark

        if scaler_enabled:
            if clip_norm > 0:
                scaler.unscale_(optimizer)
                if log_grad_norm and before_clip is not None:
                    before_clip()
                norm = torch.nn.utils.clip_grad_norm_(
                    net.parameters(),
                    clip_norm,
                    error_if_nonfinite=False,
                    foreach=None,
                )
            elif log_grad_norm:
                scaler.unscale_(optimizer)
                if before_clip is not None:
                    before_clip()
                norm = commons.grad_norm(net.parameters())
            if before_step is not None:
                before_step()
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            if update_scaler:
                scaler.update()
            scale_after = scaler.get_scale()
            stepped = (
                (scale_after >= scale_before and scale_before > 0)
                if update_scaler
                else True
            )
            if update_scaler:
                if not math.isfinite(scale_after) or scale_after < FP16_MIN_SCALE:
                    scaler.update(FP16_MIN_SCALE)
                    scale_after = FP16_MIN_SCALE
                elif scale_after > FP16_MAX_SCALE:
                    scaler.update(FP16_MAX_SCALE)
                    scale_after = FP16_MAX_SCALE
            if not stepped:
                self._skipped_steps[label] += 1
                skipped = self._skipped_steps[label]
                if self.rank == 0 and (skipped <= 10 or skipped % 50 == 0):
                    print(
                        f"Skipped {label} step {self.global_step + 1} due to FP16 overflow "
                        f"(scale {scale_before:g} -> {scale_after:g}) "
                        f"[total skipped: {skipped}]."
                    )
            return norm if log_grad_norm else None, stepped

        if clip_norm > 0 or log_grad_norm or check_finite:
            params = [p for p in net.parameters() if p.grad is not None]
            norm = (
                commons.grad_norm(params)
                if params
                else torch.tensor(0.0, device=self.device)
            )
            if log_grad_norm and before_clip is not None:
                before_clip()
            if check_finite and not self._grads_finite(norm):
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
        with torch.amp.autocast(device_type=self.device.type, enabled=False):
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
        if frame_count.device != self.device:
            return frame_count.div_(self.world_size).to(self.device)
        return frame_count.div_(self.world_size)

    def _apply_clean_finetune_grad_flags(self, net_g=None, net_d=None):
        if not self.finetune_clean_losses:
            return
        gen = (
            self.generator()
            if net_g is None
            else (net_g.module if hasattr(net_g, "module") else net_g)
        )
        combd_projs = getattr(getattr(gen, "dec", None), "combd_projs", None)
        if combd_projs is not None:
            combd_projs.requires_grad_(False)
        disc = (
            self.discriminator()
            if net_d is None
            else (net_d.module if hasattr(net_d, "module") else net_d)
        )
        num_log1p = int(getattr(disc, "num_log1p_mrd", 0))
        subs = getattr(disc, "discriminators", None)
        if num_log1p > 0 and subs is not None:
            for sub in subs[len(subs) - num_log1p :]:
                sub.requires_grad_(False)

    def _set_discriminator_requires_grad(self, enabled):
        disc = self.discriminator()
        num_log1p = int(getattr(disc, "num_log1p_mrd", 0))
        subs = getattr(disc, "discriminators", None)
        if enabled and self.finetune_clean_losses and num_log1p > 0 and subs is not None:
            active = len(subs) - num_log1p
            for idx, sub in enumerate(subs):
                sub.requires_grad_(idx < active)
            return
        self.net_d.requires_grad_(enabled)

    def _build_finetune_mrd_freq_weights(self):
        if not self.finetune_clean_losses:
            return None
        if self._mrd_freq_weights_cache is not None:
            return self._mrd_freq_weights_cache or None
        disc = self.discriminator()
        subs = getattr(disc, "discriminators", None)
        if not subs:
            return None
        num_log1p = int(getattr(disc, "num_log1p_mrd", 0))
        active = len(subs) - num_log1p if num_log1p > 0 else len(subs)
        weights = []
        any_weighted = False
        for sub in subs[:active]:
            band_slices = getattr(sub, "band_slices", None)
            if (
                sub.__class__.__name__ == "DiscriminatorR"
                and band_slices is not None
                and len(band_slices) == len(FINETUNE_MRD_BAND_WEIGHTS)
            ):
                n_bins = band_slices[-1][1]
                w = torch.ones(n_bins, device=self.device, dtype=torch.float32)
                for (lo, hi), bw in zip(band_slices, FINETUNE_MRD_BAND_WEIGHTS):
                    w[lo:hi] = float(bw)
                w = w / w.mean().clamp_min(1e-12)
                weights.append(w)
                any_weighted = True
            else:
                weights.append(None)
        self._mrd_freq_weights_cache = weights if any_weighted else False
        return self._mrd_freq_weights_cache or None

    def generator_forward(self, batch, generator, audio_only=False, spec_prepared=False):
        phone, phone_lengths, pitch, pitchf, spec, spec_lengths, wave, _, sid = batch
        if not spec_prepared:
            spec = self.prepare_spec(spec, spec_lengths)
        if self.cuda_graphs:
            torch.compiler.cudagraph_mark_step_begin()
        y_hat_intermediates = None
        use_combd_inter = self.use_combd and not self.finetune_clean_losses
        with self.autocast():
            inputs = (phone, phone_lengths, pitch, pitchf, spec, spec_lengths, sid)
            if audio_only and randomized and hasattr(generator, "discriminator_audio"):
                if use_combd_inter:
                    y_hat, ids_slice, y_hat_intermediates = generator.discriminator_audio(
                        *inputs, return_intermediates=True
                    )
                else:
                    y_hat, ids_slice = generator.discriminator_audio(*inputs)
            else:
                if use_combd_inter:
                    y_hat, ids_slice, _, z_mask, latent, y_hat_intermediates = generator(
                        *inputs, return_intermediates=True
                    )
                else:
                    y_hat, ids_slice, _, z_mask, latent = generator(*inputs)
            if self.decoder_cuda_graphs:
                y_hat = y_hat.clone()
                if y_hat_intermediates is not None:
                    y_hat_intermediates = tuple(t.clone() for t in y_hat_intermediates)
            if randomized:
                wave = commons.slice_segments(
                    wave,
                    ids_slice * self.config.data.hop_length,
                    self.config.train.segment_size,
                    dim=3,
                )
        if audio_only:
            return wave, y_hat, y_hat_intermediates
        return wave, y_hat, spec, ids_slice, z_mask, latent, y_hat_intermediates

    def discriminator_objective(
        self, wave, y_hat, y_hat_intermediates=None
    ):
        effective_intermediates = (
            None if self.finetune_clean_losses else y_hat_intermediates
        )
        if effective_intermediates is not None:
            wave_d, y_hat_d, inter_d = jitter_discriminator_pair(
                wave,
                y_hat,
                generator=self._disc_jitter_rng,
                intermediates=effective_intermediates,
            )
            sub_shift = int(
                torch.randint(0, 4, (), generator=self._disc_jitter_rng).item()
            )
            inter_d_detached = tuple(t.detach() for t in inter_d)
        else:
            wave_d, y_hat_d = jitter_discriminator_pair(
                wave, y_hat, generator=self._disc_jitter_rng
            )
            sub_shift = None
            inter_d_detached = None
        with self.autocast_d():
            if inter_d_detached is not None:
                real, fake, _, _ = self.net_d(
                    wave_d,
                    y_hat_d.detach(),
                    y_hat_intermediates=inter_d_detached,
                    full_rate_shift=sub_shift,
                    return_fmaps=False,
                )
            elif self.finetune_clean_losses:
                real, fake, _, _ = self.net_d(
                    wave_d,
                    y_hat_d.detach(),
                    return_fmaps=False,
                    skip_log1p=True,
                )
            else:
                real, fake, _, _ = self.net_d(
                    wave_d, y_hat_d.detach(), return_fmaps=False
                )
        freq_weights = self._build_finetune_mrd_freq_weights()
        return discriminator_loss(
            real, fake, return_details=False, branch_freq_weights=freq_weights
        )[0]

    def finetune_mrd_g_weight(self):
        num_mrd = int(getattr(self.discriminator(), "num_mrd", 0))
        if num_mrd <= 0:
            return 1.0
        if FINETUNE_MRD_G_WARMUP_STEPS <= 0:
            return FINETUNE_MRD_G_WEIGHT
        return (
            min(1.0, max(0, int(self.global_step)) / float(FINETUNE_MRD_G_WARMUP_STEPS))
            * FINETUNE_MRD_G_WEIGHT
        )

    def log1p_mrd_g_weight(self):
        num_log1p = int(getattr(self.discriminator(), "num_log1p_mrd", 0))
        if num_log1p <= 0:
            return 1.0
        if self.log1p_mrd_warmup_start is None:
            return LOG1P_MRD_G_WEIGHT
        elapsed = max(0, int(self.global_step) - int(self.log1p_mrd_warmup_start))
        return min(1.0, elapsed / float(LOG1P_MRD_G_WARMUP_STEPS)) * LOG1P_MRD_G_WEIGHT

    def scratch_pqmf_g_weight(self):
        if not getattr(self.discriminator(), "hybrid_msd", False):
            return 1.0
        if self.scratch_pqmf_warmup_start is None:
            return 1.0
        if SCRATCH_PQMF_G_WARMUP_STEPS <= 0:
            return 1.0
        elapsed = max(0, int(self.global_step) - int(self.scratch_pqmf_warmup_start))
        return min(1.0, elapsed / float(SCRATCH_PQMF_G_WARMUP_STEPS))

    def generator_branch_weights(self, num_outputs, *, has_combd_inter=False):
        weights = None
        w_pqmf = self.scratch_pqmf_g_weight()
        if w_pqmf < 1.0:
            pqmf_slots = 4 if has_combd_inter else 2
            if num_outputs >= 1 + pqmf_slots:
                weights = [1.0] * num_outputs
                for idx in range(1, 1 + pqmf_slots):
                    weights[idx] = w_pqmf
        if self.finetune_clean_losses:
            num_mrd = int(getattr(self.discriminator(), "num_mrd", 0))
            if num_mrd > 0 and num_mrd <= num_outputs:
                w_mrd = self.finetune_mrd_g_weight()
                if weights is None:
                    weights = [1.0] * num_outputs
                for idx in range(num_outputs - num_mrd, num_outputs):
                    weights[idx] = w_mrd
            return weights
        num_log1p = int(getattr(self.discriminator(), "num_log1p_mrd", 0))
        if num_log1p > 0 and num_log1p <= num_outputs:
            w_log1p = self.log1p_mrd_g_weight()
            if w_log1p != 1.0:
                if weights is None:
                    weights = [1.0] * num_outputs
                for idx in range(num_outputs - num_log1p, num_outputs):
                    weights[idx] = w_log1p
        return weights

    def generator_objective(self, generated, frame_count, clip_weight):
        (
            wave,
            y_hat,
            spec,
            ids_slice,
            z_mask,
            (_, z_p, m_p, logs_p, _, logs_q),
            y_hat_intermediates,
        ) = generated
        loss_mel = self.mel_loss(wave, y_hat, spec, ids_slice)
        effective_intermediates = (
            None if self.finetune_clean_losses else y_hat_intermediates
        )
        if effective_intermediates is not None:
            wave_d, y_hat_d, inter_d = jitter_discriminator_pair(
                wave,
                y_hat,
                generator=self._disc_jitter_rng,
                intermediates=effective_intermediates,
            )
            sub_shift = int(
                torch.randint(0, 4, (), generator=self._disc_jitter_rng).item()
            )
        else:
            wave_d, y_hat_d = jitter_discriminator_pair(
                wave, y_hat, generator=self._disc_jitter_rng
            )
            sub_shift = None
            inter_d = None
        with self.autocast_d():
            if inter_d is not None:
                _, fake, fmap_r, fmap_g = self.net_d_for_generator(
                    wave_d,
                    y_hat_d,
                    y_hat_intermediates=inter_d,
                    full_rate_shift=sub_shift,
                )
            elif self.finetune_clean_losses:
                _, fake, fmap_r, fmap_g = self.net_d_for_generator(
                    wave_d, y_hat_d, skip_log1p=True
                )
            else:
                _, fake, fmap_r, fmap_g = self.net_d_for_generator(wave_d, y_hat_d)

        loss_kl = kl_loss(z_p, logs_q, m_p, logs_p, z_mask, frame_count) * self.config.train.c_kl
        branch_weights = self.generator_branch_weights(
            len(fake), has_combd_inter=(inter_d is not None)
        )
        freq_weights = self._build_finetune_mrd_freq_weights()
        loss_fm = feature_loss(
            fmap_r,
            fmap_g,
            branch_weights=branch_weights,
            branch_freq_weights=freq_weights,
        )
        loss_gen = generator_loss(
            fake,
            branch_weights=branch_weights,
            branch_freq_weights=freq_weights,
        )[0]
        loss_eo = upsample_anti_imaging_loss(self.generator())
        if loss_eo is not None:
            loss_eo = loss_eo * UPSAMPLE_EO_WEIGHT
        if self.finetune_clean_losses:
            loss_mir, mir_raw = nyquist_fs2_mean_loss(y_hat, wave, return_raw=True)
            self._last_nyquist_mirror = mir_raw
            loss_mir = loss_mir * FINETUNE_FS2_MIRROR_WEIGHT
        else:
            loss_mir, mir_raw = nyquist_mirror_loss(y_hat, wave, return_raw=True)
            self._last_nyquist_mirror = mir_raw
            loss_mir = loss_mir * NYQUIST_MIRROR_WEIGHT
        if clip_weight != 1.0:
            loss_mel = loss_mel * clip_weight
            loss_fm = loss_fm * clip_weight
            loss_gen = loss_gen * clip_weight
            if loss_eo is not None:
                loss_eo = loss_eo * clip_weight
            if loss_mir is not None:
                loss_mir = loss_mir * clip_weight
        total = loss_gen + loss_fm + loss_mel + loss_kl
        if loss_eo is not None:
            total = total + loss_eo
        if loss_mir is not None:
            total = total + loss_mir
        return total, loss_gen, loss_fm, loss_mel, loss_kl

    def train_step(self, batch, frame_count_cpu=None):
        self._train_batches([batch], frame_count_cpu)

    def train_micro_step(self, batch, micro_index, total_micro_steps, frame_count_cpu=None):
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
            batches = [
                (*b[:4], self.prepare_spec(b[4], b[5]), *b[5:]) for b in batches
            ]
            spec_prepared = True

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

        for discriminator_step in range(d_step_per_g_step):
            last_d = discriminator_step + 1 == d_step_per_g_step
            self.optim_d.zero_grad(set_to_none=True)
            disc_losses = []
            replay = (
                torch.random.fork_rng(
                    devices=[] if self.device.type == "cpu" else [self.device],
                    device_type=self.device.type,
                )
                if accumulating else nullcontext()
            )
            with replay:
                for i, batch in enumerate(batches):
                    if accumulating:
                        with torch.no_grad():
                            wave, y_hat, y_hat_intermediates = self.generator_forward(
                                batch,
                                self.generator(),
                                audio_only=True,
                                spec_prepared=spec_prepared,
                            )
                    else:
                        wave, y_hat = single_output[:2]
                        y_hat_intermediates = single_output[6]
                    with self._sync_context(self.net_d, i == len(batches) - 1):
                        adv_loss = self.discriminator_objective(
                            wave,
                            y_hat,
                            y_hat_intermediates=y_hat_intermediates,
                        )
                        if accumulating:
                            adv_loss = adv_loss * weights[i]
                        self.scaler_d.scale(adv_loss).backward()
                    disc_losses.append(adv_loss.detach())
            grad_norm_d, _ = self.finish_optimizer_step(
                self.optim_d,
                self.net_d,
                log_grad_norms and last_d,
                update_scaler=True,
                before_clip=_capture_disc_sub_norms if (log_grad_norms and last_d) else None,
                label="D",
                scaler=self.scaler_d,
            )

        self.optim_d.zero_grad(set_to_none=True)
        frame_count = self.finish_frame_count_sync(frame_state)
        if accumulating and frame_count is None:
            frame_count = lengths.sum(dtype=torch.float32)

        if self.freeze_discriminator:
            self._set_discriminator_requires_grad(False)
        try:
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
                    self.scaler_g.scale(total).backward()
                if not self.args.benchmark:
                    values = torch.stack(
                        [t.detach() for t in (total, disc_losses[i], adv, fm, mel, kl)]
                    ).float()
                    losses = values if losses is None else losses + values
                    if i == len(batches) - 1:
                        spec, ids_slice = generated[2:4]
                        self.last_batch = (spec, ids_slice, generated[1].detach())
                del generated
        finally:
            if self.freeze_discriminator:
                self._set_discriminator_requires_grad(True)

        grad_norm_g, g_stepped = self.finish_optimizer_step(
            self.optim_g,
            self.net_g,
            log_grad_norms,
            update_scaler=True,
            before_step=self.exporter.wait_for_staging if self.exporter else None,
            label="G",
            scaler=self.scaler_g,
        )
        if self.ema is not None and g_stepped:
            self.ema.update()
        self.global_step += 1
        if not self.args.benchmark:
            self.record_losses(losses, (grad_norm_d, grad_norm_g), disc_sub_grad_norms)

    @staticmethod
    def _effective_conv_weight_2d(conv):
        plist = getattr(getattr(conv, "parametrizations", None), "weight", None)
        if plist is not None and hasattr(plist, "original0") and hasattr(plist, "original1"):
            g = plist.original0.detach().float()
            v = plist.original1.detach().float()
            v_flat = v.reshape(v.shape[0], -1)
            v_norm = torch.linalg.vector_norm(v_flat, dim=1, keepdim=True).clamp(min=1e-12)
            return v_flat * (g.reshape(v.shape[0], 1) / v_norm)
        w = conv.weight.detach().float()
        return w.reshape(w.shape[0], -1)

    @staticmethod
    def _conv_sv1_and_eff_rank(w_2d):
        row_sq = w_2d.pow(2).sum(dim=1)
        frob2 = row_sq.sum()
        v = w_2d[row_sq.argmax()]
        v = v / v.norm().clamp(min=1e-12)
        for _ in range(15):
            u = torch.mv(w_2d, v)
            u = u / u.norm().clamp(min=1e-12)
            v = torch.mv(w_2d.t(), u)
            v = v / v.norm().clamp(min=1e-12)
        sv1 = torch.mv(w_2d, v).norm()
        return sv1, frob2 / sv1.pow(2).clamp(min=1e-12)

    @classmethod
    @torch.no_grad()
    def _discriminator_diagnostics(cls, disc):
        subs = getattr(disc, "discriminators", ())
        sv1_values = []
        eff_rank_values = []
        for sub in subs:
            if sub.__class__.__name__ != "DiscriminatorP" or not getattr(sub, "convs", None):
                continue
            sv1, eff_rank = cls._conv_sv1_and_eff_rank(
                cls._effective_conv_weight_2d(sub.convs[-1])
            )
            sv1_values.append(sv1)
            eff_rank_values.append(eff_rank)
        out = {}
        if sv1_values:
            stats = torch.stack(
                (torch.stack(sv1_values).max(), torch.stack(eff_rank_values).min())
            ).cpu().tolist()
            out["diag/disc_p_convs4_sv1"] = float(stats[0])
            out["diag/disc_p_convs4_eff_rank"] = float(stats[1])
        if subs and subs[0].__class__.__name__ == "DiscriminatorS" and getattr(subs[0], "convs", None):
            msd0_sv1, msd0_rank = cls._conv_sv1_and_eff_rank(
                cls._effective_conv_weight_2d(subs[0].convs[-1])
            )
            msd0_stats = torch.stack((msd0_sv1, msd0_rank)).cpu().tolist()
            out["diag/msd0_conv_last_sv1"] = float(msd0_stats[0])
            out["diag/msd0_conv_last_eff_rank"] = float(msd0_stats[1])
        if getattr(disc, "hybrid_msd", False) and len(subs) >= 3:
            pqmf_sv1s, pqmf_ranks = [], []
            for sub in subs[1:3]:
                if sub.__class__.__name__ in ("DiscriminatorS", "CoMBDBlock") and getattr(sub, "convs", None):
                    sv1, rank = cls._conv_sv1_and_eff_rank(
                        cls._effective_conv_weight_2d(sub.convs[-1])
                    )
                    pqmf_sv1s.append(sv1)
                    pqmf_ranks.append(rank)
            if pqmf_sv1s:
                pqmf_stats = torch.stack(
                    (torch.stack(pqmf_sv1s).max(), torch.stack(pqmf_ranks).min())
                ).cpu().tolist()
                out["diag/pqmf_msd_conv_last_sv1"] = float(pqmf_stats[0])
                out["diag/pqmf_msd_conv_last_eff_rank"] = float(pqmf_stats[1])
        return out

    def record_losses(self, losses, grad_norms, extra_grad_norms=None):
        loss_vec = (
            losses.detach().float()
            if isinstance(losses, torch.Tensor)
            else torch.stack([loss.detach() for loss in losses]).float()
        )
        finite = torch.isfinite(loss_vec).all()
        self.loss_sums.add_(torch.where(finite, loss_vec, torch.zeros_like(loss_vec)))
        self.batch_count.add_(finite.to(self.batch_count.dtype))
        if self.global_step % self.log_interval != 0:
            return
        totals = torch.cat((self.loss_sums, self.batch_count))
        if self.world_size > 1:
            if dist.get_backend() == "gloo" and totals.is_cuda:
                totals = totals.cpu()
            dist.reduce(totals, dst=0, op=dist.ReduceOp.SUM)
        if self.rank == 0:
            finite_count = float(totals[-1].item())
            gradient_values = [
                float(value.item()) if isinstance(value, torch.Tensor) else float(value)
                for value in grad_norms
            ]
            scalars = {
                "learning_rate": self.optim_g.param_groups[0]["lr"],
                "grad/norm_d": gradient_values[0],
                "grad/norm_g": gradient_values[1],
            }
            for group in self.optim_g.param_groups:
                role = group.get("lr_role")
                if role in ("cond", "cond_layer"):
                    scalars[f"diag/lr_{role}"] = group["lr"]
                elif role == "emb":
                    scalars["diag/lr_emb"] = group["lr"]
            for group in self.optim_d.param_groups:
                if group.get("lr_role") == "finetune_mrd":
                    scalars["diag/lr_d_mrd"] = group["lr"]
                    break
            if finite_count > 0:
                loss_values = (totals[:-1] / finite_count).cpu().tolist()
                self.logged_losses = (loss_values[0], loss_values[1], loss_values[4])
                self.update_postfix()
                scalars.update(
                    {
                        "loss/g/total": loss_values[0],
                        "loss/d/adv": loss_values[1],
                        "loss/g/adv": loss_values[2],
                        "loss/g/fm": loss_values[3],
                        "loss/g/mel": loss_values[4],
                        "loss/g/kl": loss_values[5],
                    }
                )
            if extra_grad_norms:
                for key, value in extra_grad_norms.items():
                    scalars[key] = (
                        float(value.item()) if isinstance(value, torch.Tensor) else float(value)
                    )
            scalars.update(self._discriminator_diagnostics(self.discriminator()))
            with torch.no_grad():
                eo_val = upsample_anti_imaging_loss(self.generator())
            if eo_val is not None:
                scalars["diag/g_ups_last_eo"] = float(eo_val.item())
            if self._last_nyquist_mirror is not None:
                scalars["diag/g_nyquist_mirror"] = float(self._last_nyquist_mirror.item())
            elif self.finetune_clean_losses and self.last_batch is not None:
                y_hat = self.last_batch[2]
                if torch.isfinite(y_hat).all():
                    with torch.no_grad():
                        scalars["diag/g_nyquist_mirror"] = float(
                            nyquist_mirror_energy(y_hat).item()
                        )
            if self.scaler_d.is_enabled():
                scalars["diag/fp16_scale_d"] = float(self.scaler_d.get_scale())
            if self.scaler_g.is_enabled():
                scalars["diag/fp16_scale_g"] = float(self.scaler_g.get_scale())
            if self.last_batch is not None:
                y_hat = self.last_batch[2]
                if torch.isfinite(y_hat).all():
                    scalars["diag/g_dc_abs"] = float(
                        y_hat.float().mean(dim=-1).abs().mean().item()
                    )
            summarize(
                writer=self.writer,
                global_step=self.global_step,
                scalars=scalars,
            )
        self.loss_sums.zero_()
        self.batch_count.zero_()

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
        if self.last_batch is not None and torch.isfinite(self.last_batch[2]).all():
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
        if self.finetune_clean_losses:
            generator_extra["finetune_clean_losses"] = True
        if self.speaker_cond_boost_start is not None:
            generator_extra["speaker_cond_boost_start"] = self.speaker_cond_boost_start
        if self.speaker_cond_boost_peak is not None:
            generator_extra["speaker_cond_boost_peak"] = self.speaker_cond_boost_peak
        if self.cond_layer_boost_start is not None:
            generator_extra["cond_layer_boost_start"] = self.cond_layer_boost_start
        if self.cond_layer_boost_peak is not None:
            generator_extra["cond_layer_boost_peak"] = self.cond_layer_boost_peak
        if self.cond_layer_boost_steps is not None:
            generator_extra["cond_layer_boost_steps"] = self.cond_layer_boost_steps
        discriminator_extra = {"step": self.global_step}
        if self.log1p_mrd_warmup_start is not None:
            discriminator_extra["log1p_mrd_warmup_start"] = self.log1p_mrd_warmup_start
        if self.scratch_pqmf_warmup_start is not None:
            discriminator_extra["scratch_pqmf_warmup_start"] = (
                self.scratch_pqmf_warmup_start
            )
        paths = []
        for prefix, net, optimizer, scaler, extra in (
            ("D", self.net_d, self.optim_d, self.scaler_d, discriminator_extra),
            ("G", self.net_g, self.optim_g, self.scaler_g, generator_extra),
        ):
            path = os.path.join(args.experiment_dir, f"{prefix}_{suffix}.pth")
            save_checkpoint(
                net,
                optimizer,
                optimizer.param_groups[0]["initial_lr"],
                epoch,
                f"{path}.tmp",
                scaler,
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
