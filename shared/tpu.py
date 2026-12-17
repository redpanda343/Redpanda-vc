import glob
import importlib.util
import math
import os
import re
import subprocess
from contextlib import contextmanager, nullcontext

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_TPU_CACHE_DIR = os.environ.get(
    "RVC_TPU_CACHE_DIR", os.path.join(_REPO_ROOT, "assets", "tpu_cache")
)
DEFAULT_TPU_PAD_TO_FRAMES = 128


def torch_tpu_installed():
    return importlib.util.find_spec("torch_tpu") is not None


def configure_env(cache_dir=None):
    """Configure TorchTPU env vars before importing torch."""
    if os.environ.get("RVC_TPU_DISABLE_AUTOLOAD") == "1":
        os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
        return False
    if not torch_tpu_installed():
        return False
    # Ensure preinstalled torch-tpu registers the native "tpu" PrivateUse1
    # backend when torch loads, even if an image sets AUTOLOAD=0 by default.
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "1"
    mode = os.environ.get("RVC_TPU_MODE", "defer_and_fuse").strip().lower()
    if mode == "defer_and_fuse":
        os.environ.setdefault("TORCH_TPU_DEFER_AND_FUSE", "1")
    elif mode == "eager":
        os.environ.setdefault("TORCH_TPU_DEFER_AND_FUSE", "0")
    os.environ.setdefault(
        "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT",
        cache_dir or DEFAULT_TPU_CACHE_DIR,
    )
    return True


def disable_child_autoload():
    """Prevent CPU child processes (e.g. DataLoader workers) from loading TPU/PJRT."""
    os.environ["RVC_TPU_DISABLE_AUTOLOAD"] = "1"
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"


configure_env()

import torch

INSTALL_HINT = (
    "TPU support requires TorchTPU (torch-tpu). "
    "On a TPU VM, install the TPU requirements:\n"
    "    uv pip install -r requirements-tpu.txt --index-strategy unsafe-best-match"
)


def is_tpu_device(dev):
    if dev is None:
        return False
    if hasattr(dev, "type"):
        dev_type = dev.type
    elif isinstance(dev, str):
        dev_type = dev.split(":", 1)[0].strip().lower()
    else:
        dev_type = torch.device(dev).type
    return dev_type == "tpu"


def _probe_tpu_info_chips():
    """Query tpu_info without opening TPU devices or initializing PJRT."""
    try:
        from tpu_info import device as tpu_info_device

        chip_type, count = tpu_info_device.get_local_chips()
        count = int(count or 0)
        if count <= 0:
            return None, 0, None
        val = getattr(chip_type, "value", chip_type)
        name = getattr(val, "name", None) or getattr(chip_type, "name", None)
        if not name and chip_type is not None:
            name = str(chip_type)
        hbm_gib = getattr(val, "hbm_gib", None)
        if hbm_gib is not None:
            try:
                hbm_gib = int(round(float(hbm_gib)))
            except (TypeError, ValueError):
                hbm_gib = None
        return name, count, hbm_gib
    except Exception:
        return None, 0, None


def _count_local_tpu_dev_nodes():
    accel_nodes = [
        p
        for p in glob.glob("/dev/accel*")
        if re.fullmatch(r"accel\d+", os.path.basename(p))
    ]
    if accel_nodes:
        return len(accel_nodes)
    vfio_nodes = [
        p
        for p in glob.glob("/dev/vfio/[0-9]*")
        if os.path.basename(p).isdigit()
    ]
    return len(vfio_nodes)


def _chips_from_env():
    bounds = os.environ.get("TPU_CHIPS_PER_HOST_BOUNDS", "").strip()
    if bounds:
        parts = [p.strip() for p in re.split(r"[,xX]", bounds) if p.strip()]
        if parts and all(p.isdigit() for p in parts):
            prod = math.prod(int(p) for p in parts)
            if prod > 0:
                return prod
    accel_type = (
        os.environ.get("TPU_ACCELERATOR_TYPE")
        or os.environ.get("ACCELERATOR_TYPE")
        or ""
    ).strip()
    match = re.search(r"-(\d+)$", accel_type)
    if match:
        val = int(match.group(1))
        if val > 0:
            return val
    return 0


def tpu_available():
    if not torch_tpu_installed():
        return False
    if os.environ.get("PJRT_DEVICE", "").upper() == "TPU":
        return True
    if any(
        os.environ.get(name)
        for name in (
            "TPU_NAME",
            "COLAB_TPU_ADDR",
            "TPU_ACCELERATOR_TYPE",
            "TPU_CHIPS_PER_HOST_BOUNDS",
            "TPU_WORKER_ID",
            "KAGGLE_TPU_NAME",
            "ACCELERATOR_TYPE",
        )
    ):
        return True
    if _count_local_tpu_dev_nodes() > 0:
        return True
    _, probed_count, _ = _probe_tpu_info_chips()
    if probed_count > 0:
        return True
    if (
        os.environ.get("RVC_TPU_DISABLE_AUTOLOAD") != "1"
        and hasattr(torch, "accelerator")
    ):
        try:
            acc = torch.accelerator.current_accelerator(check_available=True)
            return acc is not None and acc.type == "tpu"
        except Exception:
            return False
    return False


def detect_local_tpu_chips():
    """Return (chip_name, chip_count, hbm_gib) without initializing PJRT."""
    if not torch_tpu_installed():
        return None, 0, None
    name, count, hbm_gib = _probe_tpu_info_chips()
    if count > 0:
        return name, count, hbm_gib
    if not tpu_available():
        return None, 0, None

    accel_type = (
        os.environ.get("TPU_ACCELERATOR_TYPE")
        or os.environ.get("ACCELERATOR_TYPE")
        or ""
    ).strip()
    if accel_type:
        name = re.sub(r"-\d+$", "", accel_type) or accel_type

    dev_count = _count_local_tpu_dev_nodes()
    env_count = _chips_from_env()
    count = dev_count or env_count or 1
    return name, count, None


def get_tpu_info():
    """Human-readable TPU summary for WebUI/CLI display (safe in parent process)."""
    chip_name, chip_count, hbm_gib = detect_local_tpu_chips()
    if chip_count <= 0:
        return "TPU (TorchTPU)"
    label = f"TPU {chip_name}" if chip_name else "TPU"
    chip_word = "chip" if chip_count == 1 else "chips"
    details = [f"{chip_count} {chip_word}"]
    if hbm_gib:
        details.append(f"{hbm_gib} GB HBM" + (" each" if chip_count > 1 else ""))
    return f"{label} ({', '.join(details)}) [TorchTPU]"


def is_tpu_spec(device_spec, cuda_available=None):
    """Return True if device_spec resolves to TorchTPU for extraction/training."""
    lower = str(device_spec if device_spec is not None else "").strip().lower()
    if lower == "cpu":
        return False
    if lower == "tpu" or lower.startswith("tpu:"):
        return True
    if cuda_available is None:
        cuda_available = torch.cuda.is_available()
    return (not cuda_available) and tpu_available()


def subprocess_env(use_tpu=False, base_env=None, cache_dir=None):
    """Build a child-process env that cleanly re-enables TorchTPU when needed."""
    env = dict(os.environ if base_env is None else base_env)
    if not use_tpu:
        return env
    from shared.tpu_allocator import preload_tcmalloc

    preload_tcmalloc(env)
    env.pop("RVC_TPU_DISABLE_AUTOLOAD", None)
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "1"
    mode = env.get("RVC_TPU_MODE", "defer_and_fuse").strip().lower()
    if mode == "defer_and_fuse":
        env.setdefault("TORCH_TPU_DEFER_AND_FUSE", "1")
    elif mode == "eager":
        env.setdefault("TORCH_TPU_DEFER_AND_FUSE", "0")
    env.setdefault(
        "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT",
        cache_dir or DEFAULT_TPU_CACHE_DIR,
    )
    return env


def parse_tpu_distributed_env_output(output):
    """Parse KEY=VALUE lines printed by `python -m torch.tpu.distributed`."""
    parsed = {}
    for raw_line in (output or "").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key or not key.isidentifier():
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        # Let torchrun own per-worker rank variables.
        if key in {"RANK", "LOCAL_RANK", "LOCAL_WORLD_SIZE"}:
            continue
        parsed[key] = value
    return parsed


def collect_tpu_distributed_env(python_executable, base_env=None):
    """Populate TorchTPU topology env vars via `python -m torch.tpu.distributed`."""
    env = subprocess_env(use_tpu=True, base_env=base_env)
    result = subprocess.run(
        [python_executable, "-m", "torch.tpu.distributed"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode != 0:
        if env.get("TORCH_TPU_TOPOLOGY"):
            return env
        detail = (result.stderr or result.stdout or "").strip()
        raise RuntimeError(
            "Failed to initialize multi-chip TPU topology via "
            f"`{python_executable} -m torch.tpu.distributed`: {detail or f'exit code {result.returncode}'}"
        )
    for key, value in parse_tpu_distributed_env_output(result.stdout).items():
        env.setdefault(key, value)
    return env


_CONFIGURED_PID = None
_MATMUL_PRECISION_STATE = None
_WEIGHT_NORM_PATCHED = False
_DFT_BASIS_CACHE = {}


def tpu_mode():
    return os.environ.get("RVC_TPU_MODE", "defer_and_fuse").strip().lower()


def autocast_context(device_type, enabled=True, dtype=None):
    """Return a safe autocast context even when a backend does not register AMP."""
    if not enabled:
        if not torch.amp.is_autocast_available(device_type):
            return nullcontext()
        return torch.amp.autocast(device_type=device_type, enabled=False)
    return torch.amp.autocast(device_type=device_type, enabled=True, dtype=dtype)


def bf16_supported():
    """Return True when TorchTPU supports native BF16 autocast."""
    if not tpu_available():
        return False
    require_tpu()
    if not torch.amp.is_autocast_available("tpu"):
        return False
    tpu_mod = getattr(torch, "tpu", None)
    if tpu_mod is not None and hasattr(tpu_mod, "get_amp_supported_dtype"):
        try:
            return torch.bfloat16 in tpu_mod.get_amp_supported_dtype()
        except Exception:
            return False
    return True


def _has_privateuse1_kernel(op_name):
    checker = getattr(torch._C, "_dispatch_has_kernel_for_dispatch_key", None)
    if checker is None:
        return False
    try:
        return bool(checker(op_name, "PrivateUse1"))
    except RuntimeError:
        return False


def has_native_fft():
    return _has_privateuse1_kernel("aten::_fft_r2c") and _has_privateuse1_kernel(
        "aten::_fft_c2r"
    )


def has_native_reflect_pad1d():
    return _has_privateuse1_kernel("aten::reflection_pad1d") and _has_privateuse1_kernel(
        "aten::reflection_pad1d_backward"
    )


def has_native_vector_norm():
    return _has_privateuse1_kernel("aten::linalg_vector_norm")


def reflect_pad_1d(x, pad_left, pad_right):
    """Differentiable 1D reflection padding on the last axis using pure slice/flip/cat."""
    if pad_left == 0 and pad_right == 0:
        return x
    length = x.size(-1)
    if pad_left >= length or pad_right >= length:
        raise ValueError(
            f"Reflection padding ({pad_left}, {pad_right}) must be smaller than input length {length}."
        )
    parts = []
    if pad_left > 0:
        parts.append(x[..., 1 : pad_left + 1].flip(-1))
    parts.append(x)
    if pad_right > 0:
        parts.append(x[..., -(pad_right + 1) : -1].flip(-1))
    return torch.cat(parts, dim=-1)


def _get_dft_basis(n_fft, win_size, window_type, dtype, device):
    key = (int(n_fft), int(win_size), str(window_type), dtype, str(device))
    basis = _DFT_BASIS_CACHE.get(key)
    if basis is not None:
        return basis

    if window_type == "hann":
        window = torch.hann_window(win_size, dtype=torch.float64)
    elif window_type == "ones":
        window = torch.ones(win_size, dtype=torch.float64)
    else:
        raise ValueError(f"Unsupported STFT window type: {window_type}")

    if win_size < n_fft:
        left = (n_fft - win_size) // 2
        right = n_fft - win_size - left
        window = torch.nn.functional.pad(window, (left, right))
    elif win_size > n_fft:
        raise ValueError(f"win_size ({win_size}) cannot exceed n_fft ({n_fft}).")

    n_freqs = n_fft // 2 + 1
    n = torch.arange(n_fft, dtype=torch.float64)
    k = torch.arange(n_freqs, dtype=torch.float64).unsqueeze(1)
    angles = (2.0 * math.pi / n_fft) * k * n
    cos_basis = torch.cos(angles) * window
    sin_basis = -torch.sin(angles) * window
    basis = (
        torch.cat((cos_basis, sin_basis), dim=0)
        .unsqueeze(1)
        .to(dtype=dtype, device=device)
        .contiguous()
    )
    _DFT_BASIS_CACHE[key] = basis
    return basis


def stft_magnitude_dft(
    y,
    n_fft,
    hop_size,
    win_size,
    window_type="hann",
    center=False,
    eps=1e-6,
):
    """Differentiable real-tensor STFT magnitude via Conv1d DFT basis (no complex/FFT ops)."""
    if center:
        pad = n_fft // 2
        y = reflect_pad_1d(y, pad, pad)
    basis = _get_dft_basis(n_fft, win_size, window_type, y.dtype, y.device)
    out = torch.nn.functional.conv1d(y.unsqueeze(1), basis, stride=hop_size)
    n_freqs = n_fft // 2 + 1
    real = out[:, :n_freqs, :]
    imag = out[:, n_freqs:, :]
    return torch.sqrt(real.pow(2) + imag.pow(2) + eps)


def _weight_norm_forward_tpu(weight_v, weight_g, dim):
    with autocast_context(weight_v.device.type, enabled=False):
        v_fp32 = weight_v.float()
        g_fp32 = weight_g.float()
        ndim = v_fp32.ndim
        wrapped_dim = -1 if dim is None else (dim if dim >= 0 else ndim + dim)
        global_norm = dim is None or g_fp32.ndim == 0
        dims = None if global_norm else tuple(i for i in range(ndim) if i != wrapped_dim)
        if global_norm:
            norms = torch.sqrt((v_fp32 * v_fp32).sum().clamp_min(1e-24))
        elif dims:
            norms = torch.sqrt(
                (v_fp32 * v_fp32).sum(dim=dims, keepdim=True).clamp_min(1e-24)
            )
        else:
            norms = v_fp32.abs().clamp_min(1e-12)
        g_b = g_fp32
        if dims is not None and g_fp32.ndim == 1 and ndim > 1:
            bshape = [1] * ndim
            bshape[wrapped_dim] = g_fp32.shape[0]
            g_b = g_fp32.view(bshape)
        w_fp32 = v_fp32 * (g_b / norms)
        return w_fp32.to(weight_v.dtype) if w_fp32.dtype != weight_v.dtype else w_fp32


def patch_tpu_ops():
    """Install elementary weight_norm fallback if TorchTPU lacks forward or backward kernels."""
    global _WEIGHT_NORM_PATCHED
    if _WEIGHT_NORM_PATCHED:
        return
    if (
        _has_privateuse1_kernel("aten::_weight_norm_interface")
        and _has_privateuse1_kernel("aten::_weight_norm_interface_backward")
    ):
        _WEIGHT_NORM_PATCHED = True
        return
    from torch.nn.utils.parametrizations import _WeightNorm

    orig_forward = _WeightNorm.forward

    def _tpu_weight_norm_forward(self, weight_g, weight_v):
        if weight_v.device.type != "tpu":
            return orig_forward(self, weight_g, weight_v)
        return _weight_norm_forward_tpu(weight_v, weight_g, self.dim)

    _WeightNorm.forward = _tpu_weight_norm_forward

    orig_weight_norm_fn = getattr(torch, "_weight_norm", None)
    if orig_weight_norm_fn is not None:

        def _tpu_weight_norm_fn(weight_v, weight_g, dim=0):
            if weight_v.device.type != "tpu":
                return orig_weight_norm_fn(weight_v, weight_g, dim)
            return _weight_norm_forward_tpu(weight_v, weight_g, dim)

        torch._weight_norm = _tpu_weight_norm_fn

    _WEIGHT_NORM_PATCHED = True


def set_matmul_precision(precision="highest"):
    global _MATMUL_PRECISION_STATE
    state = (os.getpid(), precision)
    if _MATMUL_PRECISION_STATE == state:
        return
    try:
        torch.set_float32_matmul_precision(precision)
    except Exception as error:
        print(f"Could not set TPU matmul precision to {precision}: {error}")
    _MATMUL_PRECISION_STATE = state


def require_tpu():
    """Ensure TorchTPU is loaded and configured for this process."""
    global _CONFIGURED_PID
    if not torch_tpu_installed():
        raise RuntimeError(INSTALL_HINT)
    pid = os.getpid()
    if _CONFIGURED_PID != pid:
        os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "1"
    import torch_tpu

    loader = getattr(torch_tpu, "_loader", None)
    if loader is not None and not getattr(loader, "_LOADED", False):
        load_fn = getattr(loader, "load", None)
        if load_fn is not None:
            load_fn()

    if _CONFIGURED_PID != pid:
        set_matmul_precision("highest")
        patch_tpu_ops()
        _CONFIGURED_PID = pid
    return torch_tpu


def device(index=None):
    require_tpu()
    if index is not None:
        return torch.device("tpu", int(index))
    if hasattr(torch, "accelerator"):
        try:
            return torch.device("tpu", int(torch.accelerator.current_device_index()))
        except Exception:
            pass
    return torch.device("tpu")


def device_count():
    if not tpu_available():
        return 0
    try:
        require_tpu()
        if hasattr(torch, "accelerator"):
            return max(1, int(torch.accelerator.device_count()))
    except Exception:
        return 1
    return 1


def sync():
    if hasattr(torch, "accelerator"):
        torch.accelerator.synchronize()


def get_rng_state(dev=None):
    tpu_mod = getattr(torch, "tpu", None)
    getter = getattr(tpu_mod, "get_rng_state", None) if tpu_mod is not None else None
    if getter is None:
        return None
    try:
        return getter(dev) if dev is not None else getter()
    except TypeError:
        try:
            return getter()
        except Exception:
            return None
    except Exception:
        return None


def set_rng_state(state, dev=None):
    if state is None:
        return False
    tpu_mod = getattr(torch, "tpu", None)
    setter = getattr(tpu_mod, "set_rng_state", None) if tpu_mod is not None else None
    if setter is None:
        return False
    try:
        if dev is not None:
            setter(state, dev)
        else:
            setter(state)
        return True
    except TypeError:
        try:
            setter(state)
            return True
        except Exception:
            return False
    except Exception:
        return False


def seed_tpu_only(seed):
    """Seed the TPU RNG without advancing or overwriting CPU RNG state."""
    seed = int(seed)
    tpu_mod = getattr(torch, "tpu", None)
    for fn_name in ("manual_seed", "manual_seed_all"):
        seeder = getattr(tpu_mod, fn_name, None) if tpu_mod is not None else None
        if callable(seeder):
            try:
                seeder(seed)
                return True
            except Exception:
                pass
    cpu_state = torch.get_rng_state()
    try:
        torch.manual_seed(seed)
    finally:
        torch.set_rng_state(cpu_state)
    return True


def fork_rng_devices(dev):
    if dev is None or dev.type == "cpu":
        return []
    if dev.type == "tpu":
        tpu_mod = getattr(torch, "tpu", None)
        if (
            tpu_mod is None
            or not hasattr(tpu_mod, "get_rng_state")
            or not hasattr(tpu_mod, "set_rng_state")
            or get_rng_state(dev) is None
        ):
            return []
    return [dev]


@contextmanager
def fork_rng_context(dev):
    """Fork CPU and device RNG safely, including TorchTPU signature variants."""
    if dev is None or dev.type == "cpu":
        with torch.random.fork_rng(devices=[], device_type="cpu"):
            yield
        return
    if dev.type == "tpu":
        cpu_state = torch.get_rng_state()
        tpu_state = get_rng_state(dev)
        try:
            yield
        finally:
            torch.set_rng_state(cpu_state)
            if tpu_state is not None:
                set_rng_state(tpu_state, dev)
        return
    with torch.random.fork_rng(devices=[dev], device_type=dev.type):
        yield


def torchrun_active():
    try:
        return (
            "RANK" in os.environ
            and "WORLD_SIZE" in os.environ
            and int(os.environ["WORLD_SIZE"]) > 1
        )
    except ValueError:
        return False


def distributed_backend():
    import torch.distributed as dist

    checker = getattr(dist, "is_backend_available", None)
    if callable(checker):
        try:
            if checker("tpu_dist"):
                return "tpu_dist"
        except Exception:
            pass
    return "tpu_dist" if torch_tpu_installed() else "gloo"
