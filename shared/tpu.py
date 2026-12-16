import glob
import importlib.util
import os

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_TPU_CACHE_DIR = os.environ.get(
    "RVC_TPU_CACHE_DIR", os.path.join(_REPO_ROOT, "assets", "tpu_cache")
)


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
    if glob.glob("/dev/accel*") or glob.glob("/dev/vfio/[0-9]*"):
        return True
    if hasattr(torch, "accelerator"):
        try:
            acc = torch.accelerator.current_accelerator(check_available=True)
            return acc is not None and acc.type == "tpu"
        except Exception:
            return False
    return False


_CONFIGURED_PID = None
_MATMUL_PRECISION_STATE = None
_WEIGHT_NORM_PATCHED = False


def _has_privateuse1_kernel(op_name):
    checker = getattr(torch._C, "_dispatch_has_kernel_for_dispatch_key", None)
    if checker is None:
        return False
    try:
        return bool(checker(op_name, "PrivateUse1"))
    except RuntimeError:
        return False


def _weight_norm_forward_tpu(weight_v, weight_g, dim):
    with torch.amp.autocast(device_type=weight_v.device.type, enabled=False):
        v_fp32 = weight_v.float()
        g_fp32 = weight_g.float()
        ndim = v_fp32.ndim
        wrapped_dim = -1 if dim is None else (dim if dim >= 0 else ndim + dim)
        global_norm = dim is None or g_fp32.ndim == 0
        dims = None if global_norm else tuple(i for i in range(ndim) if i != wrapped_dim)
        if global_norm:
            norms = torch.sqrt((v_fp32 * v_fp32).sum())
        elif dims:
            norms = torch.sqrt((v_fp32 * v_fp32).sum(dim=dims, keepdim=True))
        else:
            norms = v_fp32.abs()
        g_b = g_fp32
        if dims is not None and g_fp32.ndim == 1 and ndim > 1:
            bshape = [1] * ndim
            bshape[wrapped_dim] = g_fp32.shape[0]
            g_b = g_fp32.view(bshape)
        w_fp32 = v_fp32 * (g_b / norms.clamp_min(1e-12))
        return w_fp32.to(weight_v.dtype) if w_fp32.dtype != weight_v.dtype else w_fp32


def patch_tpu_ops():
    """Install elementary weight_norm forward fallback if TorchTPU lacks the kernel."""
    global _WEIGHT_NORM_PATCHED
    if _WEIGHT_NORM_PATCHED:
        return
    if _has_privateuse1_kernel("aten::_weight_norm_interface"):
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
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "1"
    import torch_tpu

    loader = getattr(torch_tpu, "_loader", None)
    if loader is not None and not getattr(loader, "_LOADED", False):
        load_fn = getattr(loader, "load", None)
        if load_fn is not None:
            load_fn()

    pid = os.getpid()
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
