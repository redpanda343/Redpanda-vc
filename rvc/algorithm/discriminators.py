import math

import torch
import torch.nn.functional as F
from torch.nn.utils import parametrize
from torch.nn.utils.parametrizations import weight_norm
from torch.utils.checkpoint import checkpoint

from rvc.algorithm.commons import get_padding
from rvc.algorithm.residuals import LRELU_SLOPE

# PQMF anti-aliasing downsampler specs for Fs/2 (16 kHz) and Fs/4 (8 kHz):
# (subbands, taps, cutoff_ratio, kaiser_beta).
PQMF_SPECS = (
    (2, 256, 0.25, 10.0),
    (4, 192, 0.13, 10.0),
)
MPD_PERIODS = (2, 3, 5, 7, 11, 17, 23, 37)


if hasattr(torch, "get_autocast_dtype"):
    def _fp16_autocast_active(device_type: str) -> bool:
        """True only when FP16 autocast is active (BF16 shares FP32's exponent range)."""
        return (
            torch.is_autocast_enabled(device_type)
            and torch.get_autocast_dtype(device_type) == torch.float16
        )
else:
    def _fp16_autocast_active(device_type: str) -> bool:
        """True only when FP16 autocast is active (BF16 shares FP32's exponent range)."""
        if device_type == "cuda":
            return (
                torch.is_autocast_enabled()
                and torch.get_autocast_gpu_dtype() == torch.float16
            )
        if device_type == "cpu":
            return (
                torch.is_autocast_cpu_enabled()
                and torch.get_autocast_cpu_dtype() == torch.float16
            )
        return False


class PQMFDownsampler(torch.nn.Module):
    """Anti-aliasing PQMF lowest-subband downsampler."""

    def __init__(self, subbands: int, taps: int, cutoff_ratio: float, beta: float):
        super().__init__()
        if taps % 2 != 0:
            raise ValueError(f"PQMF taps must be even, got {taps}.")
        if not (0.0 < cutoff_ratio < 1.0):
            raise ValueError(f"PQMF cutoff_ratio must be in (0, 1), got {cutoff_ratio}.")
        self.subbands = int(subbands)
        self.taps = int(taps)
        self.pad = self.taps // 2
        self.edge_trim = (self.pad + self.subbands - 1) // self.subbands

        idx = torch.arange(self.taps + 1, dtype=torch.float64) - 0.5 * self.taps
        h_proto = float(cutoff_ratio) * torch.sinc(float(cutoff_ratio) * idx)
        window = torch.kaiser_window(
            self.taps + 1, periodic=False, beta=float(beta), dtype=torch.float64
        )
        h_b0 = (
            2.0
            * (h_proto * window)
            * torch.cos((math.pi / (2.0 * self.subbands)) * idx + math.pi / 4.0)
        )
        self.register_buffer(
            "analysis_filter",
            h_b0.to(dtype=torch.float32).view(1, 1, -1),
            persistent=False,
        )

    def trim_edges(self, x: torch.Tensor) -> torch.Tensor:
        """Drop boundary samples affected by reflect-padding."""
        trim = self.edge_trim
        if trim > 0 and x.size(-1) > 2 * trim:
            return x[..., trim:-trim].contiguous()
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            pad_mode = "reflect" if x.size(-1) > self.pad else "constant"
            x_f32 = F.pad(x.float(), (self.pad, self.pad), mode=pad_mode)
            y = F.conv1d(x_f32, self.analysis_filter.float(), stride=self.subbands)
        return y.to(dtype=orig_dtype)


def _remove_dc(x: torch.Tensor) -> torch.Tensor:
    """Remove per-clip DC offset so discriminators cannot exploit mean shifts."""
    return x - x.mean(dim=-1, keepdim=True, dtype=torch.float32).to(x.dtype)


def _remove_subsonic(x: torch.Tensor, kernel_size: int) -> torch.Tensor:
    """Zero-phase 2-pass moving-average high-pass blocking inaudible <10 Hz drift."""
    k = int(kernel_size)
    if k <= 1 or x.size(-1) <= k:
        return _remove_dc(x)
    pad = k // 2
    orig_dtype = x.dtype
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        x32 = x.float()
        lp = F.avg_pool1d(F.pad(x32, (pad, pad), mode="reflect"), k, stride=1)
        lp = F.avg_pool1d(F.pad(lp, (pad, pad), mode="reflect"), k, stride=1)
        out = x32 - lp
    return out.to(dtype=orig_dtype)


class MultiPeriodDiscriminator(torch.nn.Module):
    """32 kHz 11-branch hybrid discriminator: OG MSD-0, PQMF HiFi-GAN MSD-1/2, and 8 MPDs."""

    def __init__(self, checkpointing: bool = False):
        super().__init__()
        self.checkpointing = checkpointing
        scales = [
            DiscriminatorS(full_msd=False),
            DiscriminatorS(full_msd=True, subsonic_hp_kernel=281),
            DiscriminatorS(full_msd=True, subsonic_hp_kernel=141),
        ]
        self.num_scales = len(scales)
        self.pqmf_scales = torch.nn.ModuleList(
            PQMFDownsampler(subbands, taps, cutoff_ratio, beta)
            for subbands, taps, cutoff_ratio, beta in PQMF_SPECS
        )
        self.discriminators = torch.nn.ModuleList(
            scales + [DiscriminatorP(p) for p in MPD_PERIODS]
        )

    def _run_sub_discriminator(self, d, y, y_hat):
        if self.training and self.checkpointing:
            y_d_r, fmap_r = checkpoint(d, y, use_reentrant=False)
            y_d_g, fmap_g = checkpoint(d, y_hat, use_reentrant=False)
            return y_d_r, y_d_g, fmap_r, fmap_g
        with parametrize.cached():
            y_d_r, fmap_r = d(y)
            y_d_g, fmap_g = d(y_hat)
        return y_d_r, y_d_g, fmap_r, fmap_g

    def forward(self, y, y_hat, return_fmaps: bool = True):
        y_d_rs, y_d_gs = [], []
        fmap_rs = [] if return_fmaps else None
        fmap_gs = [] if return_fmaps else None
        checkpoint_active = self.training and self.checkpointing

        if not return_fmaps and not checkpoint_active:
            both = torch.cat([y, y_hat], dim=0)
            for i, d in enumerate(self.discriminators):
                if 0 < i < self.num_scales:
                    pqmf = self.pqmf_scales[i - 1]
                    inp = pqmf.trim_edges(pqmf(both))
                else:
                    inp = both
                out, _ = d(inp)
                y_d_r, y_d_g = out.chunk(2, dim=0)
                y_d_rs.append(y_d_r)
                y_d_gs.append(y_d_g)
            return y_d_rs, y_d_gs, None, None

        for i, d in enumerate(self.discriminators):
            if 0 < i < self.num_scales:
                pqmf = self.pqmf_scales[i - 1]
                real = pqmf.trim_edges(pqmf(y))
                fake = pqmf.trim_edges(pqmf(y_hat))
            else:
                real, fake = y, y_hat
            y_d_r, y_d_g, fmap_r, fmap_g = self._run_sub_discriminator(d, real, fake)
            y_d_rs.append(y_d_r)
            y_d_gs.append(y_d_g)
            if return_fmaps:
                fmap_rs.append(fmap_r)
                fmap_gs.append(fmap_g)

        return y_d_rs, y_d_gs, fmap_rs, fmap_gs


class DiscriminatorS(torch.nn.Module):
    """Multi-scale waveform discriminator (compact 6-conv OG or 7-conv HiFi-GAN)."""

    def __init__(self, full_msd: bool = False, subsonic_hp_kernel: int = 0):
        super().__init__()
        self.subsonic_hp_kernel = int(subsonic_hp_kernel)

        if full_msd:
            layers = [
                (1, 128, 15, 1, 1),
                (128, 128, 41, 2, 4),
                (128, 256, 41, 2, 16),
                (256, 512, 41, 4, 16),
                (512, 1024, 41, 4, 16),
                (1024, 1024, 41, 1, 16),
                (1024, 1024, 5, 1, 1),
            ]
        else:
            layers = [
                (1, 16, 15, 1, 1),
                (16, 64, 41, 4, 4),
                (64, 256, 41, 4, 16),
                (256, 1024, 41, 4, 64),
                (1024, 1024, 41, 4, 256),
                (1024, 1024, 5, 1, 1),
            ]
        self.convs = torch.nn.ModuleList(
            weight_norm(
                torch.nn.Conv1d(in_ch, out_ch, k, stride, padding=k // 2, groups=groups)
            )
            for in_ch, out_ch, k, stride, groups in layers
        )
        self.conv_post = weight_norm(torch.nn.Conv1d(1024, 1, 3, 1, padding=1))
        self.lrelu = torch.nn.LeakyReLU(LRELU_SLOPE, inplace=False)

    def forward(self, x):
        if self.subsonic_hp_kernel > 1:
            x = _remove_subsonic(x, self.subsonic_hp_kernel)
        else:
            x = _remove_dc(x)
        fp16_guard = _fp16_autocast_active(x.device.type)
        fmap = []
        for idx, conv in enumerate(self.convs):
            if idx <= 1 and fp16_guard:
                with torch.amp.autocast(x.device.type, enabled=False):
                    x = self.lrelu(conv(x.to(conv.weight.dtype)))
            else:
                x = self.lrelu(conv(x))
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        x = torch.flatten(x, 1, -1)
        return x, fmap


class DiscriminatorP(torch.nn.Module):
    """Multi-period 2D discriminator operating on reshaped waveform periods."""

    def __init__(self, period: int, kernel_size: int = 5, stride: int = 3):
        super().__init__()
        self.period = period

        in_channels = [1, 32, 128, 512, 1024]
        out_channels = [32, 128, 512, 1024, 1024]
        strides = [3, 3, 3, 3, 1]

        self.convs = torch.nn.ModuleList(
            [
                weight_norm(
                    torch.nn.Conv2d(
                        in_ch,
                        out_ch,
                        (kernel_size, 1),
                        (s, 1),
                        padding=(get_padding(kernel_size, 1), 0),
                    )
                )
                for in_ch, out_ch, s in zip(in_channels, out_channels, strides)
            ]
        )
        self.conv_post = weight_norm(torch.nn.Conv2d(1024, 1, (3, 1), 1, padding=(1, 0)))
        self.lrelu = torch.nn.LeakyReLU(LRELU_SLOPE, inplace=True)

    def forward(self, x):
        x = _remove_dc(x)
        fmap = []
        b, c, t = x.shape
        if t % self.period != 0:
            n_pad = self.period - (t % self.period)
            x = F.pad(x, (0, n_pad), "reflect")
        x = x.view(b, c, -1, self.period)

        fp16_guard = _fp16_autocast_active(x.device.type)
        for idx, conv in enumerate(self.convs):
            if idx == 0 and fp16_guard:
                with torch.amp.autocast(x.device.type, enabled=False):
                    x = self.lrelu(conv(x.to(conv.weight.dtype)))
            else:
                x = self.lrelu(conv(x))
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        x = torch.flatten(x, 1, -1)
        return x, fmap
