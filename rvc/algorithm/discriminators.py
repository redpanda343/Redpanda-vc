import math

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.nn.utils.parametrizations import weight_norm

from rvc.algorithm.commons import get_padding
from rvc.algorithm.residuals import LRELU_SLOPE

# Descript Audio Codec-style frequency sub-bands (fraction of Nyquist) for 32 kHz MRD:
# 0-1.6, 1.6-4.0, 4.0-8.0 (breaths/sibilants), 8.0-12.0 (air), 12.0-16.0 kHz (top air/aliasing).
MRD_32K_BANDS = ((0.0, 0.1), (0.1, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0))

# Appended log1p(k * mag) Multi-Band MRD branches for 32 kHz quiet breath / inhale texture.
# Under normalized=True STFT, k=100 lifts -42 dB breaths next to loud vowels while keeping
# -90 dB silence near 0 (~0.003).
MRD_32K_LOG1P_RESOLUTIONS = ([512, 64, 320], [1024, 160, 800])
MRD_32K_LOG1P_SCALE = 100.0

# Avocodo (arXiv:2206.13404, Table 6) PQMF parameters for Fs/2 (N=2) and Fs/4 (N=4) downsampling.
COMBD_PQMF_SPECS = (
    (2, 256, 0.25, 10.0),
    (4, 192, 0.13, 10.0),
)


class PQMFDownsampler(torch.nn.Module):
    """Anti-aliasing PQMF lowest-subband (b_1) downsampler from Avocodo (arXiv:2206.13404)."""

    def __init__(self, subbands: int, taps: int, cutoff_ratio: float, beta: float):
        super().__init__()
        if taps % 2 != 0:
            raise ValueError(f"PQMF taps must be even, got {taps}.")
        if not (0.0 < cutoff_ratio < 1.0):
            raise ValueError(f"PQMF cutoff_ratio must be in (0, 1), got {cutoff_ratio}.")
        self.subbands = int(subbands)
        self.taps = int(taps)
        self.cutoff_ratio = float(cutoff_ratio)
        self.beta = float(beta)
        self.pad = self.taps // 2
        self.edge_trim = (self.pad + self.subbands - 1) // self.subbands

        # Kaiser-windowed sinc prototype filter (length taps + 1) computed in FP64.
        idx = torch.arange(self.taps + 1, dtype=torch.float64) - 0.5 * self.taps
        h_proto = self.cutoff_ratio * torch.sinc(self.cutoff_ratio * idx)
        window = torch.kaiser_window(
            self.taps + 1, periodic=False, beta=self.beta, dtype=torch.float64
        )
        h_proto = h_proto * window

        # Cosine-modulated analysis filter for the lowest sub-band (k = 0).
        h_b0 = (
            2.0
            * h_proto
            * torch.cos(
                (math.pi / (2.0 * self.subbands)) * idx + math.pi / 4.0
            )
        )
        self.register_buffer(
            "analysis_filter",
            h_b0.to(dtype=torch.float32).view(1, 1, -1),
            persistent=False,
        )

    def trim_edges(self, x: torch.Tensor) -> torch.Tensor:
        """Drop boundary samples affected by reflect-padding so PQMF crops match continuous audio."""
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
    """Remove per-clip DC offset so scale discriminators cannot exploit residual mean shifts."""
    return x - x.mean(dim=-1, keepdim=True, dtype=torch.float32).to(x.dtype)


class MultiPeriodDiscriminator(torch.nn.Module):
    """
    Multi-period discriminator.

    This class implements a multi-period discriminator, which is used to
    discriminate between real and fake audio signals. The discriminator
    is composed of a series of convolutional layers that are applied to
    the input signal at different periods.

    Args:
        checkpointing (bool): Whether to use gradient checkpointing.
            Defaults to False.
        version (str): Discriminator architecture version ("v1", "v2", or "v3").
            Defaults to "v2".
        full_msd (bool): Replace the compact scale branch with HiFi-GAN's three scales.
        sample_rate (int): Audio sample rate in Hz (used to select v3 MRD STFT resolutions).
            Defaults to 22000.
    """

    def __init__(
        self,
        checkpointing: bool = False,
        version: str = "v2",
        full_msd: bool = False,
        sample_rate: int = 22000,
    ):
        super().__init__()

        self.sample_rate = int(sample_rate)
        mrd_kwargs = {}
        log1p_resolutions = []
        if version == "v1":
            periods = [2, 3, 5, 7, 11, 17]
            resolutions = []
        elif version == "v2":
            periods = [2, 3, 5, 7, 11, 17, 23, 37]
            resolutions = []
        elif version == "v3":
            periods = [2, 3, 5, 7, 11]
            if self.sample_rate == 32000:
                resolutions = [[1024, 160, 800], [2048, 320, 1600], [512, 64, 320]]
                mrd_kwargs = {
                    "bands": MRD_32K_BANDS,
                    "use_hann_window": True,
                    "normalized_stft": True,
                }
                log1p_resolutions = list(MRD_32K_LOG1P_RESOLUTIONS)
            else:
                resolutions = [[1024, 120, 600], [2048, 220, 1100], [512, 50, 240]]

        self.checkpointing = checkpointing
        self._compiled_pairs = None
        self._compiled_combd_triples = None
        self.use_pqmf_scales = bool(full_msd and self.sample_rate == 32000)
        if full_msd:
            scales = [DiscriminatorS(full_msd=True) for _ in range(3)]
        else:
            scales = [DiscriminatorS()]
        self.num_scales = len(scales)
        self.num_log1p_mrd = len(log1p_resolutions)
        if self.use_pqmf_scales:
            self.scale_pool = None
            self.pqmf_scales = torch.nn.ModuleList(
                [
                    PQMFDownsampler(subbands, taps, cutoff_ratio, beta)
                    for subbands, taps, cutoff_ratio, beta in COMBD_PQMF_SPECS
                ]
            )
        else:
            self.scale_pool = torch.nn.AvgPool1d(4, 2, padding=2) if full_msd else None
            self.pqmf_scales = None
        self.discriminators = torch.nn.ModuleList(
            scales
            + [DiscriminatorP(p) for p in periods]
            + [DiscriminatorR(r, **mrd_kwargs) for r in resolutions]
            + [
                DiscriminatorR(r, log1p_scale=MRD_32K_LOG1P_SCALE, **mrd_kwargs)
                for r in log1p_resolutions
            ]
        )

    def _run_sub_discriminator(self, d, y, y_hat):
        if self.training and self.checkpointing:
            y_d_r, fmap_r = checkpoint(d, y, use_reentrant=False)
            y_d_g, fmap_g = checkpoint(d, y_hat, use_reentrant=False)
        else:
            y_d_r, fmap_r = d(y)
            y_d_g, fmap_g = d(y_hat)
        return y_d_r, y_d_g, fmap_r, fmap_g

    def _run_combd_sub_discriminator(self, d, y, y_hat, y_hat_inter):
        if self.training and self.checkpointing:
            y_d_r, fmap_r = checkpoint(d, y, use_reentrant=False)
            y_d_g, fmap_g = checkpoint(d, y_hat, use_reentrant=False)
            y_d_i, fmap_i = checkpoint(d, y_hat_inter, use_reentrant=False)
        else:
            y_d_r, fmap_r = d(y)
            y_d_g, fmap_g = d(y_hat)
            y_d_i, fmap_i = d(y_hat_inter)
        return y_d_r, y_d_g, y_d_i, fmap_r, fmap_g, fmap_i

    def compile_submodules(self, mode: str = "default"):
        # Compile each sub-discriminator's (real, fake) pair separately so
        # real/fake outputs stay disjoint under CUDA Graphs while each
        # discriminator still releases gradients to DDP during backward.
        # Give each closure a distinct code object so the sub-discriminators
        # do not share TorchDynamo's default recompile_limit (8).
        # Leave DiscriminatorR eager: torch.stft(..., return_complex=True) triggers
        # TorchInductor's complex-op fallback warning and runs slower than eager.
        compiled = []
        for index, d in enumerate(self.discriminators):
            def pair(y, y_hat, disc=d):
                return self._run_sub_discriminator(disc, y, y_hat)

            if isinstance(d, DiscriminatorR):
                compiled.append(pair)
                continue

            name = f"_compiled_sub_disc_{index}"
            pair.__name__ = name
            pair.__code__ = pair.__code__.replace(co_name=name)
            compiled.append(torch.compile(pair, mode=mode))
        self._compiled_pairs = compiled

        if self.use_pqmf_scales:
            combd_triples = []
            for scale_idx in range(1, self.num_scales):
                d = self.discriminators[scale_idx]

                def triple(y, y_hat, y_hat_inter, disc=d):
                    return self._run_combd_sub_discriminator(
                        disc, y, y_hat, y_hat_inter
                    )

                name = f"_compiled_combd_disc_{scale_idx}"
                triple.__name__ = name
                triple.__code__ = triple.__code__.replace(co_name=name)
                combd_triples.append(torch.compile(triple, mode=mode))
            self._compiled_combd_triples = combd_triples
        else:
            self._compiled_combd_triples = None

    def forward(self, y, y_hat, y_hat_intermediates=None, full_rate_shift=None):
        y_d_rs, y_d_gs, fmap_rs, fmap_gs = [], [], [], []
        if full_rate_shift is not None and y.size(-1) > 4:
            shift = int(full_rate_shift)
            full_len = y.size(-1) - 4
            y_full = y[..., shift : shift + full_len].contiguous()
            y_hat_full = y_hat[..., shift : shift + full_len].contiguous()
        else:
            y_full, y_hat_full = y, y_hat
        real, fake = y_full, y_hat_full
        for i, d in enumerate(self.discriminators):
            if self.use_pqmf_scales and 0 < i < self.num_scales:
                pqmf = self.pqmf_scales[i - 1]
                real_s = pqmf.trim_edges(pqmf(y))
                fake_s = pqmf.trim_edges(pqmf(y_hat))
                if y_hat_intermediates is not None:
                    inter_s = pqmf.trim_edges(y_hat_intermediates[i - 1])
                    if self._compiled_combd_triples is not None:
                        y_d_r, y_d_g, y_d_i, fmap_r, fmap_g, fmap_i = (
                            self._compiled_combd_triples[i - 1](
                                real_s, fake_s, inter_s
                            )
                        )
                    else:
                        y_d_r, y_d_g, y_d_i, fmap_r, fmap_g, fmap_i = (
                            self._run_combd_sub_discriminator(
                                d, real_s, fake_s, inter_s
                            )
                        )
                    y_d_rs.append(y_d_r)
                    y_d_gs.append(y_d_g)
                    fmap_rs.append(fmap_r)
                    fmap_gs.append(fmap_g)
                    y_d_rs.append(y_d_r)
                    y_d_gs.append(y_d_i)
                    fmap_rs.append(fmap_r)
                    fmap_gs.append(fmap_i)
                    continue
                if self._compiled_pairs is not None:
                    y_d_r, y_d_g, fmap_r, fmap_g = self._compiled_pairs[i](
                        real_s, fake_s
                    )
                else:
                    y_d_r, y_d_g, fmap_r, fmap_g = self._run_sub_discriminator(
                        d, real_s, fake_s
                    )
                y_d_rs.append(y_d_r)
                y_d_gs.append(y_d_g)
                fmap_rs.append(fmap_r)
                fmap_gs.append(fmap_g)
                continue

            # Pool cumulatively for non-PQMF MSD only. Period and STFT branches use raw audio.
            if 0 < i < self.num_scales:
                real, fake = self.scale_pool(real), self.scale_pool(fake)
            elif i == self.num_scales:
                real, fake = y_full, y_hat_full
            if self._compiled_pairs is not None:
                y_d_r, y_d_g, fmap_r, fmap_g = self._compiled_pairs[i](real, fake)
            else:
                y_d_r, y_d_g, fmap_r, fmap_g = self._run_sub_discriminator(d, real, fake)
            y_d_rs.append(y_d_r)
            y_d_gs.append(y_d_g)
            fmap_rs.append(fmap_r)
            fmap_gs.append(fmap_g)

        return y_d_rs, y_d_gs, fmap_rs, fmap_gs


class DiscriminatorS(torch.nn.Module):
    """
    Discriminator for the short-term component.

    This class implements a discriminator for the short-term component
    of the audio signal. The discriminator is composed of a series of
    convolutional layers that are applied to the input signal.
    """

    def __init__(self, full_msd: bool = False):
        super().__init__()

        # (input channels, output channels, kernel, stride, groups)
        if full_msd:
            # HiFi-GAN, https://github.com/jik876/hifi-gan/blob/master/models.py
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
            weight_norm(torch.nn.Conv1d(in_ch, out_ch, k, stride, padding=k // 2, groups=groups))
            for in_ch, out_ch, k, stride, groups in layers
        )
        self.conv_post = weight_norm(torch.nn.Conv1d(1024, 1, 3, 1, padding=1))
        self.lrelu = torch.nn.LeakyReLU(LRELU_SLOPE, inplace=False)

    def forward(self, x):
        x = _remove_dc(x)
        fmap = []
        for idx, conv in enumerate(self.convs):
            if idx <= 1:
                # Keep the first two convs in FP32 under autocast so quiet/silent
                # clips and MSD-2 convs.1 bias grads cannot overflow in FP16.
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
    """
    Discriminator for the long-term component.

    This class implements a discriminator for the long-term component
    of the audio signal. The discriminator is composed of a series of
    convolutional layers that are applied to the input signal at a given
    period.

    Args:
        period (int): Period of the discriminator.
        kernel_size (int): Kernel size of the convolutional layers. Defaults to 5.
        stride (int): Stride of the convolutional layers. Defaults to 3.
    """

    def __init__(
        self,
        period: int,
        kernel_size: int = 5,
        stride: int = 3,
    ):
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
            x = torch.nn.functional.pad(x, (0, n_pad), "reflect")
        x = x.view(b, c, -1, self.period)

        for idx, conv in enumerate(self.convs):
            if idx == 0:
                # Keep the full-resolution input conv in FP32 under autocast: on quiet
                # or silent clips, coherent spatial gradients into the 32-channel bias
                # overflow FP16 even at low loss scales.
                with torch.amp.autocast(x.device.type, enabled=False):
                    x = self.lrelu(conv(x.to(conv.weight.dtype)))
            else:
                x = self.lrelu(conv(x))
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        x = torch.flatten(x, 1, -1)
        return x, fmap


class DiscriminatorR(torch.nn.Module):
    @staticmethod
    def _make_conv_stack():
        return torch.nn.ModuleList(
            [
                weight_norm(
                    torch.nn.Conv2d(
                        1,
                        32,
                        (3, 9),
                        padding=(1, 4),
                    )
                ),
                weight_norm(
                    torch.nn.Conv2d(
                        32,
                        32,
                        (3, 9),
                        stride=(1, 2),
                        padding=(1, 4),
                    )
                ),
                weight_norm(
                    torch.nn.Conv2d(
                        32,
                        32,
                        (3, 9),
                        stride=(1, 2),
                        padding=(1, 4),
                    )
                ),
                weight_norm(
                    torch.nn.Conv2d(
                        32,
                        32,
                        (3, 9),
                        stride=(1, 2),
                        padding=(1, 4),
                    )
                ),
                weight_norm(
                    torch.nn.Conv2d(
                        32,
                        32,
                        (3, 3),
                        padding=(1, 1),
                    )
                ),
            ]
        )

    def __init__(
        self,
        resolution,
        *,
        bands=None,
        use_hann_window: bool = False,
        normalized_stft: bool = False,
        log1p_scale: float = 0.0,
    ):
        super().__init__()

        self.resolution = resolution
        self.lrelu_slope = 0.1
        self.use_hann_window = bool(use_hann_window)
        self.normalized_stft = bool(normalized_stft)
        self.log1p_scale = float(log1p_scale)
        self.bands = tuple(bands) if bands is not None else None

        win_length = resolution[2]
        window = (
            torch.hann_window(win_length, dtype=torch.float32)
            if self.use_hann_window
            else torch.ones(win_length, dtype=torch.float32)
        )
        self.register_buffer("window", window, persistent=False)

        if self.bands is not None:
            n_bins = resolution[0] // 2 + 1
            self.band_slices = [
                (int(lo * n_bins), int(hi * n_bins)) for lo, hi in self.bands
            ]
            self.convs = None
            self.band_convs = torch.nn.ModuleList(
                [self._make_conv_stack() for _ in self.band_slices]
            )
        else:
            self.band_slices = None
            self.convs = self._make_conv_stack()
            self.band_convs = None

        self.conv_post = weight_norm(torch.nn.Conv2d(32, 1, (3, 3), padding=(1, 1)))

    def forward(self, x):
        fmap = []

        # spectrogram() already outputs FP32, and DiscriminatorR is tiny and eager.
        # Run the full MRD branch in FP32 under autocast so quiet/silent STFT frames
        # cannot overflow convs.0/convs.1+ bias grads in FP16.
        with torch.amp.autocast(x.device.type, enabled=False):
            spec = self.spectrogram(x).unsqueeze(1).to(self.conv_post.bias.dtype)

            if self.band_convs is not None:
                band_xs = [spec[:, :, lo:hi, :] for lo, hi in self.band_slices]
                num_layers = len(self.band_convs[0])
                for layer_idx in range(num_layers):
                    band_xs = [
                        F.leaky_relu(
                            stack[layer_idx](bx), self.lrelu_slope, inplace=True
                        )
                        for bx, stack in zip(band_xs, self.band_convs)
                    ]
                    fmap.append(torch.cat(band_xs, dim=2))
                x = fmap[-1]
            else:
                x = spec
                for layer in self.convs:
                    x = F.leaky_relu(layer(x), self.lrelu_slope, inplace=True)
                    fmap.append(x)

            x = self.conv_post(x)
            fmap.append(x)

        return torch.flatten(x, 1, -1), fmap

    def spectrogram(self, x):
        n_fft, hop_length, win_length = self.resolution
        pad = int((n_fft - hop_length) / 2)
        with torch.autocast(x.device.type, enabled=False):
            x = _remove_dc(x.float())
            x = F.pad(
                x,
                (pad, pad),
                mode="reflect",
            ).squeeze(1)
            x = torch.stft(
                x,
                n_fft=n_fft,
                hop_length=hop_length,
                win_length=win_length,
                window=self.window.to(device=x.device, dtype=torch.float32),
                center=False,
                normalized=self.normalized_stft,
                return_complex=True,
            )

            eps = 1e-9 if self.log1p_scale > 0.0 else 1e-6
            mag = torch.sqrt(x.real.pow(2) + x.imag.pow(2) + eps)  # [B, F, TT]
            if self.log1p_scale > 0.0:
                mag = torch.log1p(self.log1p_scale * mag)

        return mag
