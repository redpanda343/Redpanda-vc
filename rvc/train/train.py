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
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from random import randint

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from tqdm import tqdm

now_dir = os.getcwd()
sys.path.append(os.path.join(now_dir))

from rvc.algorithm import commons
from rvc.train.losses import discriminator_loss, feature_loss, generator_loss, kl_loss
from rvc.train.mel_processing import (
    MultiScaleMelSpectrogramLoss,
    mel_spectrogram_torch,
    spec_to_mel_torch,
    spectrogram_torch,
)
from rvc.train.process.extract_model import extract_model
from rvc.train.utils import (
    HParams,
    load_checkpoint,
    load_wav_to_torch,
    plot_spectrogram_to_numpy,
    replace_keys_in_dict,
    save_checkpoint,
    summarize,
)

BUCKET_BOUNDARIES = (100, 200, 300, 400, 500, 600, 700, 800, 900)
LATEST_CHECKPOINT_SUFFIX = 2333333
DEFAULT_DDP_BUCKET_CAP_MB = 50
DEFAULT_WEIGHT_DECAY = 0.01
DISC_JITTER_SHIFT = 256
UPSAMPLE_EO_WEIGHT = 4.0
NYQUIST_MIRROR_WEIGHT = 40.0
FINETUNE_FS2_MIRROR_WEIGHT = 3.0
FP16_D_INIT_SCALE = 2048.0
FP16_G_INIT_SCALE = 512.0
FP16_MIN_SCALE = 1.0
FP16_MAX_SCALE = 65536.0

SPEAKER_MATCH_CLIPS = 8
SPEAKER_MATCH_TOP_K = 4
SPEAKER_MATCH_COARSE_THRESHOLD = 160
SPEAKER_MATCH_COARSE_TOP_N = 24
SPEAKER_MATCH_BLEND_TOLERANCE = 1.015

PRECISION_MODES = ("fp16_bf16", "fp32_bf16", "fp16", "bf16", "fp32")
DEFAULT_PRECISION = "fp16_bf16"

torch.backends.cudnn.deterministic = False
logging.getLogger("torch").setLevel(logging.ERROR)


def configure_cuda():
    torch.backends.cudnn.benchmark = True
    if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
        torch.backends.cuda.matmul.fp32_precision = "tf32"
        torch.backends.cudnn.fp32_precision = "tf32"
    else:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


class AsyncInferenceExporter:
    """Export inference .pth files on a background thread without stalling GPU steps."""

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
        return {
            key: value.detach().to(
                device="cpu",
                dtype=export_dtype if value.is_floating_point() else value.dtype,
                copy=True,
            )
            for key, value in state_dict.items()
            if "enc_q" not in key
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


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description="Finetune a 32 kHz RVC v2 HiFi-GAN model.")
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--sample-rate", type=int, default=32000)
    parser.add_argument("--total-steps", type=int, required=True)
    parser.add_argument(
        "--save-every-steps",
        type=int,
        required=True,
        help="Save G and D checkpoints every N steps. The final step always saves.",
    )
    parser.add_argument("--batch-size", type=int, default=8, help="Clips per GPU per step.")
    parser.add_argument("--gpus", default="0", help="CUDA device indices joined by -, e.g. 0-1.")
    parser.add_argument(
        "--precision",
        choices=("auto", *PRECISION_MODES),
        default="auto",
        help="Mixed-precision mode (auto reads assets/config.json, defaulting to fp16_bf16).",
    )
    parser.add_argument("--vocoder", default="HiFi-GAN")
    parser.add_argument("--version", default="v2")
    parser.add_argument("--pretrained-g", default="")
    parser.add_argument("--pretrained-d", default="")
    parser.add_argument("--save-only-latest", action="store_true")
    parser.add_argument("--save-every-weights", action="store_true")
    parser.add_argument("--cache-data-in-gpu", action="store_true")
    parser.add_argument("--cleanup", action="store_true")
    parser.add_argument("--checkpointing", action="store_true")
    parser.add_argument(
        "--l1-mel-loss",
        action="store_true",
        help="Use classic RVC single-scale log-mel L1 loss instead of multi-scale mel spectrogram loss.",
    )
    args = parser.parse_args(argv)

    try:
        args.gpu_ids = parse_gpu_ids(args.gpus)
    except ValueError as error:
        parser.error(str(error))
    for name in ("total_steps", "save_every_steps", "batch_size"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be at least 1.")
    if args.version != "v2":
        parser.error("Only RVC v2 training is supported.")
    if args.sample_rate != 32000:
        parser.error("Only 32000 Hz training is supported.")
    if args.vocoder != "HiFi-GAN":
        parser.error("Only HiFi-GAN training is supported.")

    args.experiment_dir = os.path.join(now_dir, "logs", args.model_name)
    args.configured_precision = (
        configured_precision() if args.precision == "auto" else args.precision
    )
    args.train_dtype = torch.float32
    args.d_train_dtype = torch.float32
    args.export_dtype = torch.float32
    args.reduce_dtype = torch.float32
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
    configured_feature_dim = int(getattr(config.model, "text_enc_hidden_dim", 768))
    if configured_feature_dim != 768:
        raise ValueError(
            f"RVC v2 training requires 768-channel features, "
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
            f"Error: Pretrained model sample rate ({config.data.sample_rate} Hz) "
            f"does not match dataset audio sample rate ({sr} Hz)."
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
    if len(device_ids) == 1:
        return torch.float32
    if args.train_dtype == torch.float32 and args.d_train_dtype == torch.float32:
        return torch.float32
    nccl_ready = sys.platform != "win32" and dist.is_nccl_available()
    if nccl_ready and torch.cuda.nccl.version() >= (2, 10):
        if capabilities is None:
            capabilities = [torch.cuda.get_device_capability(i) for i in device_ids]
        if all(cap[0] >= 8 for cap in capabilities):
            return torch.bfloat16
    return torch.float32


def wrap_ddp(model, device, reduce_dtype, static_graph=False):
    ddp = DDP(
        model,
        device_ids=[device.index] if device.type == "cuda" else None,
        bucket_cap_mb=DEFAULT_DDP_BUCKET_CAP_MB,
        gradient_as_bucket_view=True,
        static_graph=static_graph,
    )
    if device.type == "cuda" and dist.get_backend() == "gloo":
        ddp.register_comm_hook(None, cpu_allreduce_hook)
    elif device.type == "cuda" and reduce_dtype != torch.float32:
        ddp.register_comm_hook(None, make_compress_hook(reduce_dtype))
    return ddp


def _activation_matched_speaker_vector(
    vec,
    valid_rows,
    dec_cond_weight=None,
    target_dc_norm=None,
    max_norm=None,
):
    """Scale a candidate speaker embedding so its norm and dec.cond activation match pretrained speakers."""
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


def build_optimizer_param_groups(model, weight_decay=DEFAULT_WEIGHT_DECAY):
    """Build the 2-group checkpoint-compatible layout with uniform AdamW weight decay."""
    embedding_ids = {
        id(module.weight)
        for module in model.modules()
        if isinstance(module, torch.nn.Embedding)
    }
    kernels, other = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_other = (
            id(param) in embedding_ids
            or param.ndim <= 1
            or name.endswith((".bias", ".original1", ".weight_v"))
        )
        (other if is_other else kernels).append(param)
    groups = []
    if kernels:
        groups.append({"params": kernels, "weight_decay": weight_decay})
    if other:
        groups.append({"params": other, "weight_decay": weight_decay})
    return groups


def jitter_discriminator_pair(wave, y_hat, max_shift=DISC_JITTER_SHIFT, generator=None):
    """Crop (wave, y_hat) at a shared random offset in [0, max_shift) with fixed length."""
    length = min(wave.size(-1), y_hat.size(-1))
    if max_shift <= 0 or length <= max_shift * 2:
        return wave, y_hat
    offset = int(torch.randint(0, max_shift, (), generator=generator).item())
    out_len = length - max_shift
    return (
        wave[..., offset : offset + out_len].contiguous(),
        y_hat[..., offset : offset + out_len].contiguous(),
    )


def upsample_anti_imaging_loss(generator):
    """Penalize even/odd tap imbalance on stride-2 even-kernel ConvTranspose1d upsamplers."""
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
    return sum(losses) if losses else None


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
    """Compute per-clip, per-bin squared mirror coherence for Fs/2 (and optionally Fs/4) axes."""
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


def nyquist_mirror_loss(y_hat, wave, *, return_raw=False):
    """Penalize per-clip Fs/2 and Fs/4 mirror coherence above the real batch floor."""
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
    """Penalize clip-mean Fs/2 mirror coherence above 1.5x the real batch mean floor."""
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

    fresh_run = args.cleanup or not any(latest_checkpoint_pair(args.experiment_dir))
    if fresh_run and not (args.pretrained_g or args.pretrained_d):
        from shared.tools.pretrained_selector import pretrained_selector

        args.pretrained_g, args.pretrained_d = pretrained_selector(
            args.vocoder, args.sample_rate, args.version
        )
    if fresh_run:
        has_g = args.pretrained_g not in ("", "None")
        has_d = args.pretrained_d not in ("", "None")
        if not has_g or not has_d:
            raise ValueError(
                "Training from scratch is disabled; pretrained G and D weights are required."
            )

    world_size = len(device_ids)
    if world_size > 1:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ.setdefault(var, "1")
    if args.cleanup:
        remove_previous_attempt(args.experiment_dir)
    launch_workers(args, config, device_type, device_ids)


def launch_workers(args, config, device_type, device_ids):
    world_size = len(device_ids)
    if world_size == 1:
        run(0, 1, args, config, device_type, device_ids)
        return
    os.environ["MASTER_PORT"] = str(randint(20000, 55555))
    mp.spawn(
        run,
        args=(world_size, args, config, device_type, device_ids),
        nprocs=world_size,
        join=True,
    )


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


def run(rank, world_size, args, config, device_type, device_ids):
    faulthandler.enable()
    if world_size > 1:
        threads = 1 if device_type == "cuda" else max(1, available_cpu_count() // world_size)
        torch.set_num_threads(threads)
    device_id = device_ids[rank]
    if device_type == "cuda":
        torch.cuda.set_device(device_id)
        device = torch.device("cuda", device_id)
        configure_cuda()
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
        Trainer(rank, world_size, args, config, device).fit()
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

        self.g_dtype = args.train_dtype
        self.d_dtype = args.d_train_dtype
        self.use_amp_g = device.type == "cuda" and self.g_dtype in (
            torch.bfloat16,
            torch.float16,
        )
        self.use_amp_d = device.type == "cuda" and self.d_dtype in (
            torch.bfloat16,
            torch.float16,
        )
        self.cache_in_gpu = device.type == "cuda" and getattr(args, "cache_data_in_gpu", False)
        self.workers = max(1, min(4, available_cpu_count() // world_size))
        self.defer_spec = False
        self.input_stream = None
        self.pending_rng = None
        self.global_step = 0
        self.loss_sums = torch.zeros(6, device=device, dtype=torch.float32)
        self.batch_count = torch.zeros(1, device=device, dtype=torch.float32)
        self.cache = None
        self.dataset = None
        self.loader = None
        self.last_batch = None
        self.writer = None
        self.exporter = None
        self.progress = None
        self.epoch = 0
        self.epoch_step = 0
        self.logged_losses = None
        self._skipped_steps = {"D": 0, "G": 0}
        self._disc_jitter_rng = torch.Generator(device="cpu")
        self._disc_jitter_rng.manual_seed(int(config.train.seed) + int(rank))
        self._last_nyquist_mirror = None
        self.finetune_clean_losses = False
        self._pretrained_emb_g_candidates = None

    def fit(self):
        self.build_data()
        last_g, last_d = latest_checkpoint_pair(self.args.experiment_dir)
        self.build_models(last_g)
        epoch, start_batch = self.restore(last_g, last_d)
        for optimizer in (self.optim_g, self.optim_d):
            for group in optimizer.param_groups:
                group.setdefault("initial_lr", group["lr"])

        if self.rank == 0:
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(
                log_dir=os.path.join(self.args.experiment_dir, "eval"),
                purge_step=self.global_step + 1 if self.global_step else 0,
                max_queue=1000,
            )
            self.exporter = AsyncInferenceExporter(self.device)
            print(self.summary(last_g))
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

    def summary(self, last_g):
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
            f"{args.total_steps} steps (saving every {args.save_every_steps})",
        ]
        if getattr(args, "l1_mel_loss", False):
            parts.append("L1 mel loss")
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
        )
        self.sampler = DistributedBucketSampler(
            self.dataset,
            self.args.batch_size,
            list(BUCKET_BOUNDARIES),
            num_replicas=self.world_size,
            rank=self.rank,
            shuffle=True,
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

    def build_models(self, last_g):
        from rvc.algorithm.discriminators import MultiPeriodDiscriminator
        from rvc.algorithm.synthesizers import Synthesizer

        config, args = self.config, self.args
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
        if not last_g:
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
            randomized=True,
        )
        if spk_dim < config.model.spk_embed_dim:
            net_g.emb_g = torch.nn.Embedding.from_pretrained(
                net_g.emb_g.weight[:spk_dim].detach().clone(), freeze=False
            )
            config.model.spk_embed_dim = spk_dim

        self.finetune_clean_losses = (
            bool(saved_clean_losses)
            if saved_clean_losses is not None
            else (int(config.model.spk_embed_dim) == 1)
        )
        net_g = net_g.to(self.device)
        net_d = MultiPeriodDiscriminator(checkpointing=args.checkpointing).to(self.device)

        adam_options = {"fused": self.device.type == "cuda"}
        base_lr = float(config.train.learning_rate)
        adam_eps = float(config.train.eps)
        self.optim_g = torch.optim.AdamW(
            build_optimizer_param_groups(net_g),
            base_lr,
            betas=config.train.betas,
            eps=adam_eps,
            **adam_options,
        )
        self.optim_d = torch.optim.AdamW(
            build_optimizer_param_groups(net_d),
            base_lr,
            betas=config.train.betas,
            eps=adam_eps,
            **adam_options,
        )
        if getattr(args, "l1_mel_loss", False):
            self.fn_mel_loss = torch.nn.L1Loss()
        else:
            self.fn_mel_loss = MultiScaleMelSpectrogramLoss(
                sample_rate=config.data.sample_rate
            )

        if self.world_size > 1:
            net_g = wrap_ddp(net_g, self.device, args.reduce_dtype, static_graph=True)
            net_d = wrap_ddp(net_d, self.device, args.reduce_dtype, static_graph=False)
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

    def restore(self, last_g, last_d):
        if last_g or last_d:
            try:
                if not (last_g and last_d):
                    raise FileNotFoundError(
                        "resuming needs a G_*.pth and a D_*.pth checkpoint with the same suffix"
                    )
                _, _, _, _, d_scaler_dict, d_extra = load_checkpoint(
                    last_d, self.net_d, self.optim_d
                )
                _, _, _, epoch, g_scaler_dict, extra = load_checkpoint(
                    last_g, self.net_g, self.optim_g
                )
            except Exception as e:
                print(f"Could not resume from the checkpoints in {self.args.experiment_dir}: {e}")
                print("Fix or remove them, or enable cleanup to start over from the pretrained models.")
                sys.exit(1)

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
            saved_clean = extra.get("finetune_clean_losses")
            self.finetune_clean_losses = (
                bool(saved_clean)
                if saved_clean is not None
                else (int(self.config.model.spk_embed_dim) == 1)
            )
            self._disc_jitter_rng.manual_seed(
                int(self.config.train.seed)
                + int(self.rank)
                + int(self.global_step) * 1009
            )
            self.pending_rng = extra.get("rng")
            return epoch, int(start_batch)

        self.load_pretrained(self.net_g, self.args.pretrained_g, "G", match_speakers=True)
        if (
            self.config.model.spk_embed_dim == 1
            and self._pretrained_emb_g_candidates is not None
        ):
            self.match_target_speaker_embedding()
        self.load_pretrained(self.net_d, self.args.pretrained_d, "D")
        return 1, 0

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

    def load_pretrained(self, net, path, label, match_speakers=False):
        if path in ("", "None"):
            return False
        target = net.module if hasattr(net, "module") else net
        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=True)["model"]
            ckpt = replace_keys_in_dict(
                replace_keys_in_dict(
                    ckpt, ".weight_v", ".parametrizations.weight.original1"
                ),
                ".weight_g",
                ".parametrizations.weight.original0",
            )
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
            target.load_state_dict(ckpt)
            del ckpt
            return True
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
        return collate(chosen) if chosen else None

    def match_target_speaker_embedding(self):
        """Select or blend the closest pretrained speaker embedding for single-speaker finetuning."""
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

                    wave_seg = commons.slice_segments(wave, ids * hop, seg_size, dim=3)
                    if getattr(self.args, "l1_mel_loss", False):
                        spec = self.prepare_spec(spec, spec_lengths)

                    gen.eval()
                    with torch.no_grad(), self.autocast():
                        m_p, _, _ = gen.enc_p(phone, pitch, phone_lengths)
                        offsets = torch.arange(-ctx, seg_frames + ctx, device=self.device)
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
                        pitchf_ctx = pitchf.gather(1, index)

                        def score_vec(g_vec, sub_n=None):
                            n = bsz if sub_n is None else min(bsz, sub_n)
                            g = (
                                g_vec.to(device=self.device, dtype=m_p_ctx.dtype)
                                .view(1, -1, 1)
                                .expand(n, -1, 1)
                            )
                            z = (
                                gen.flow(m_p_ctx[:n], x_mask_ctx[:n], g=g, reverse=True)
                                * x_mask_ctx[:n]
                            )
                            y_hat = gen.dec.forward(z, pitchf_ctx[:n], g=g)
                            if ctx > 0:
                                trim = ctx * hop
                                y_hat = y_hat[..., trim:-trim].contiguous()
                            return float(
                                self.mel_loss(
                                    wave_seg[:n], y_hat, spec[:n], ids[:n]
                                ).item()
                            )

                        n_cand = int(candidates.shape[0])
                        if n_cand > SPEAKER_MATCH_COARSE_THRESHOLD and bsz > 2:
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
                        act_mean_vec = gen.emb_g.weight.detach()[0].float().cpu().clone()
                        loss_mean = score_vec(act_mean_vec)

                        top_k = min(SPEAKER_MATCH_TOP_K, int(cand_idx.numel()))
                        tk_vals, tk_pos = torch.topk(scored_losses, k=top_k, largest=False)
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
                            score_vec(blend_vec) if blend_vec is not None else float("inf")
                        )

                        chosen_vec = act_mean_vec
                        if (
                            blend_vec is not None
                            and math.isfinite(loss_blend)
                            and loss_blend <= loss_top1 * SPEAKER_MATCH_BLEND_TOLERANCE
                            and loss_blend < loss_mean
                        ):
                            chosen_vec = blend_vec
                            matched = True
                        elif math.isfinite(loss_top1) and loss_top1 < loss_mean:
                            chosen_vec = top1_vec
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
        for batch, frame_count_cpu in self.batches():
            if self.pending_rng is not None:
                self.restore_rng(self.pending_rng)
                self.pending_rng = None
            self.set_learning_rate(epoch)
            self.train_step(batch, frame_count_cpu=frame_count_cpu)
            self.epoch_step += 1
            self.progress.update(1)
            final = self.global_step >= self.args.total_steps
            if final or self.global_step % self.args.save_every_steps == 0:
                self.save(epoch, final)
            if final:
                break

    def set_learning_rate(self, epoch):
        factor = self.config.train.lr_decay ** (epoch - 1)
        for optimizer in (self.optim_g, self.optim_d):
            for group in optimizer.param_groups:
                group["lr"] = group["initial_lr"] * factor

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
        scaler,
        *,
        before_step=None,
        before_clip=None,
        label="model",
    ):
        norm = None
        if scaler.is_enabled():
            if log_grad_norm:
                scaler.unscale_(optimizer)
                if before_clip is not None:
                    before_clip()
                norm = commons.grad_norm(net.parameters())
            if before_step is not None:
                before_step()
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            scale_after = scaler.get_scale()
            stepped = scale_after >= scale_before and scale_before > 0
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

        params = [p for p in net.parameters() if p.grad is not None]
        norm = (
            commons.grad_norm(params)
            if params
            else torch.tensor(0.0, device=self.device)
        )
        if log_grad_norm and before_clip is not None:
            before_clip()
        if not self._grads_finite(norm):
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
        if before_step is not None:
            before_step()
        optimizer.step()
        return norm if log_grad_norm else None, True

    def mel_loss(self, wave, y_hat, spec=None, ids_slice=None):
        config = self.config
        if not getattr(self.args, "l1_mel_loss", False):
            return self.fn_mel_loss(wave, y_hat) * config.train.c_mel / 3.0
        with torch.amp.autocast(device_type=self.device.type, enabled=False):
            wave_mel = spec_to_mel_torch(
                commons.slice_segments(
                    spec, ids_slice, self.segment_frames, dim=3
                ).float(),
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
            frame_count = (
                torch.tensor(frame_count_cpu, dtype=torch.float32)
                if frame_count_cpu is not None
                else spec_lengths.sum(dtype=torch.float32).cpu()
            )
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

    def generator_forward(self, batch):
        phone, phone_lengths, pitch, pitchf, spec, spec_lengths, wave, _, sid = batch
        spec = self.prepare_spec(spec, spec_lengths)
        with self.autocast():
            y_hat, ids_slice, _, z_mask, latent = self.net_g(
                phone, phone_lengths, pitch, pitchf, spec, spec_lengths, sid
            )
            wave = commons.slice_segments(
                wave,
                ids_slice * self.config.data.hop_length,
                self.config.train.segment_size,
                dim=3,
            )
        return wave, y_hat, spec, ids_slice, z_mask, latent

    def discriminator_objective(self, wave, y_hat):
        wave_d, y_hat_d = jitter_discriminator_pair(
            wave, y_hat, generator=self._disc_jitter_rng
        )
        with self.autocast_d():
            real, fake, _, _ = self.net_d(wave_d, y_hat_d.detach(), return_fmaps=False)
        return discriminator_loss(real, fake, return_details=False)[0]

    def generator_objective(self, generated, frame_count):
        wave, y_hat, spec, ids_slice, z_mask, (_, z_p, m_p, logs_p, _, logs_q) = generated
        # Build the mel branch first to match RVC's waveform gradient accumulation order.
        loss_mel = self.mel_loss(wave, y_hat, spec, ids_slice)
        wave_d, y_hat_d = jitter_discriminator_pair(
            wave, y_hat, generator=self._disc_jitter_rng
        )
        with self.autocast_d():
            _, fake, fmap_r, fmap_g = self.net_d_for_generator(wave_d, y_hat_d)

        loss_kl = kl_loss(z_p, logs_q, m_p, logs_p, z_mask, frame_count) * self.config.train.c_kl
        loss_fm = feature_loss(fmap_r, fmap_g)
        loss_gen = generator_loss(fake)[0]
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

        total = loss_gen + loss_fm + loss_mel + loss_kl
        if loss_eo is not None:
            total = total + loss_eo
        if loss_mir is not None:
            total = total + loss_mir
        return total, loss_gen, loss_fm, loss_mel, loss_kl

    def train_step(self, batch, frame_count_cpu=None):
        self.last_batch = None
        log_grad_norms = (
            self.rank == 0 and (self.global_step + 1) % self.log_interval == 0
        )
        frame_state = self.start_frame_count_sync(batch[5], frame_count_cpu)

        self.optim_g.zero_grad(set_to_none=True)
        generated = self.generator_forward(batch)
        disc_sub_grad_norms = {}

        def _capture_disc_sub_norms():
            subs = getattr(self.discriminator(), "discriminators", None)
            if not subs:
                return
            scale_params = [
                p for sub in subs if sub.__class__.__name__ == "DiscriminatorS" for p in sub.parameters()
            ]
            period_params = [
                p for sub in subs if sub.__class__.__name__ == "DiscriminatorP" for p in sub.parameters()
            ]
            if scale_params:
                disc_sub_grad_norms["grad/norm_d_scale"] = commons.grad_norm(scale_params)
            if period_params:
                disc_sub_grad_norms["grad/norm_d_period"] = commons.grad_norm(period_params)

        self.optim_d.zero_grad(set_to_none=True)
        adv_d = self.discriminator_objective(generated[0], generated[1])
        self.scaler_d.scale(adv_d).backward()
        grad_norm_d, _ = self.finish_optimizer_step(
            self.optim_d,
            self.net_d,
            log_grad_norms,
            self.scaler_d,
            before_clip=_capture_disc_sub_norms if log_grad_norms else None,
            label="D",
        )
        self.optim_d.zero_grad(set_to_none=True)

        frame_count = self.finish_frame_count_sync(frame_state)
        if self.freeze_discriminator:
            self.net_d.requires_grad_(False)
        try:
            total, adv_g, fm, mel, kl = self.generator_objective(generated, frame_count)
            self.scaler_g.scale(total).backward()
            losses = torch.stack(
                [t.detach() for t in (total, adv_d.detach(), adv_g, fm, mel, kl)]
            ).float()
            self.last_batch = (generated[2], generated[3], generated[1].detach())
            del generated
        finally:
            if self.freeze_discriminator:
                self.net_d.requires_grad_(True)

        grad_norm_g, _ = self.finish_optimizer_step(
            self.optim_g,
            self.net_g,
            log_grad_norms,
            self.scaler_g,
            before_step=self.exporter.wait_for_staging if self.exporter else None,
            label="G",
        )
        self.global_step += 1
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
        sv1_values, eff_rank_values = [], []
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
        if subs and getattr(subs[0], "convs", None):
            msd0_sv1, msd0_rank = cls._conv_sv1_and_eff_rank(
                cls._effective_conv_weight_2d(subs[0].convs[-1])
            )
            msd0_stats = torch.stack((msd0_sv1, msd0_rank)).cpu().tolist()
            out["diag/msd0_conv_last_sv1"] = float(msd0_stats[0])
            out["diag/msd0_conv_last_eff_rank"] = float(msd0_stats[1])
        if len(subs) >= 3:
            pqmf_sv1s, pqmf_ranks = [], []
            for sub in subs[1:3]:
                if getattr(sub, "convs", None):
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
        loss_vec = losses.detach().float()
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
            summarize(writer=self.writer, global_step=self.global_step, scalars=scalars)
        self.loss_sums.zero_()
        self.batch_count.zero_()

    def generator(self):
        return self.net_g.module if hasattr(self.net_g, "module") else self.net_g

    def discriminator(self):
        return self.net_d.module if hasattr(self.net_d, "module") else self.net_d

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
        y_mel = commons.slice_segments(mel, ids_slice, self.segment_frames, dim=3)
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
                state_dict=self.generator().state_dict(),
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
        if self.finetune_clean_losses:
            generator_extra["finetune_clean_losses"] = True
        discriminator_extra = {"step": self.global_step}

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
