from typing import Optional

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.nn.utils.parametrizations import spectral_norm, weight_norm

from rvc.algorithm.commons import get_padding
from rvc.algorithm.residuals import LRELU_SLOPE


class MultiPeriodDiscriminator(torch.nn.Module):
    """
    Multi-period discriminator.

    This class implements a multi-period discriminator, which is used to
    discriminate between real and fake audio signals. The discriminator
    is composed of a series of convolutional layers that are applied to
    the input signal at different periods.

    Args:
        use_spectral_norm (bool): Use spectral normalization for period, resolution
            and scale discriminators.
        checkpointing (bool): Whether to use gradient checkpointing.
            Defaults to False.
        version (str): Discriminator architecture version ("v1", "v2", or "v3").
            Defaults to "v2".
        scale_spectral_norm (bool, optional): Override normalization for the first
            scale discriminator (MSD-0). Defaults to None (uses use_spectral_norm).
        full_msd (bool): Replace the compact scale branch with HiFi-GAN's three scales.
    """

    def __init__(
        self,
        use_spectral_norm: bool = False,
        checkpointing: bool = False,
        version: str = "v2",
        scale_spectral_norm: Optional[bool] = None,
        full_msd: bool = False,
    ):
        super().__init__()

        if version == "v1":
            periods = [2, 3, 5, 7, 11, 17]
            resolutions = []
        elif version == "v2":
            periods = [2, 3, 5, 7, 11, 17, 23, 37]
            resolutions = []
        elif version == "v3":
            periods = [2, 3, 5, 7, 11]
            resolutions = [[1024, 120, 600], [2048, 240, 1200], [512, 50, 240]]

        self.checkpointing = checkpointing
        self._compiled_pairs = None
        use_scale_sn = (
            use_spectral_norm if scale_spectral_norm is None else scale_spectral_norm
        )
        if full_msd:
            scales = [
                DiscriminatorS(
                    use_spectral_norm=(i == 0 and use_scale_sn), full_msd=True
                )
                for i in range(3)
            ]
        else:
            scales = [DiscriminatorS(use_spectral_norm=use_scale_sn)]
        self.num_scales = len(scales)
        self.scale_pool = torch.nn.AvgPool1d(4, 2, padding=2) if full_msd else None
        self.discriminators = torch.nn.ModuleList(
            scales
            + [DiscriminatorP(p, use_spectral_norm=use_spectral_norm) for p in periods]
            + [
                DiscriminatorR(r, use_spectral_norm=use_spectral_norm)
                for r in resolutions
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

    def forward(self, y, y_hat):
        y_d_rs, y_d_gs, fmap_rs, fmap_gs = [], [], [], []
        real, fake = y, y_hat
        for i, d in enumerate(self.discriminators):
            # Pool cumulatively for the MSD only. Period and STFT branches use raw audio.
            if 0 < i < self.num_scales:
                real, fake = self.scale_pool(real), self.scale_pool(fake)
            elif i == self.num_scales:
                real, fake = y, y_hat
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

    def __init__(self, use_spectral_norm: bool = False, full_msd: bool = False):
        super().__init__()

        norm_f = spectral_norm if use_spectral_norm else weight_norm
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
            norm_f(torch.nn.Conv1d(in_ch, out_ch, k, stride, padding=k // 2, groups=groups))
            for in_ch, out_ch, k, stride, groups in layers
        )
        self.conv_post = norm_f(torch.nn.Conv1d(1024, 1, 3, 1, padding=1))
        self.lrelu = torch.nn.LeakyReLU(LRELU_SLOPE, inplace=True)

    def forward(self, x):
        fmap = []
        for conv in self.convs:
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
        use_spectral_norm (bool): Whether to use spectral normalization. Defaults to False.
    """

    def __init__(
        self,
        period: int,
        kernel_size: int = 5,
        stride: int = 3,
        use_spectral_norm: bool = False,
    ):
        super().__init__()
        self.period = period
        norm_f = spectral_norm if use_spectral_norm else weight_norm

        in_channels = [1, 32, 128, 512, 1024]
        out_channels = [32, 128, 512, 1024, 1024]
        strides = [3, 3, 3, 3, 1]

        self.convs = torch.nn.ModuleList(
            [
                norm_f(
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

        self.conv_post = norm_f(torch.nn.Conv2d(1024, 1, (3, 1), 1, padding=(1, 0)))
        self.lrelu = torch.nn.LeakyReLU(LRELU_SLOPE, inplace=True)

    def forward(self, x):
        fmap = []
        b, c, t = x.shape
        if t % self.period != 0:
            n_pad = self.period - (t % self.period)
            x = torch.nn.functional.pad(x, (0, n_pad), "reflect")
        x = x.view(b, c, -1, self.period)

        for conv in self.convs:
            x = self.lrelu(conv(x))
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        x = torch.flatten(x, 1, -1)
        return x, fmap


class DiscriminatorR(torch.nn.Module):
    def __init__(self, resolution, use_spectral_norm=False):
        super().__init__()

        self.resolution = resolution
        self.lrelu_slope = 0.1
        norm_f = spectral_norm if use_spectral_norm else weight_norm

        self.convs = torch.nn.ModuleList(
            [
                norm_f(
                    torch.nn.Conv2d(
                        1,
                        32,
                        (3, 9),
                        padding=(1, 4),
                    )
                ),
                norm_f(
                    torch.nn.Conv2d(
                        32,
                        32,
                        (3, 9),
                        stride=(1, 2),
                        padding=(1, 4),
                    )
                ),
                norm_f(
                    torch.nn.Conv2d(
                        32,
                        32,
                        (3, 9),
                        stride=(1, 2),
                        padding=(1, 4),
                    )
                ),
                norm_f(
                    torch.nn.Conv2d(
                        32,
                        32,
                        (3, 9),
                        stride=(1, 2),
                        padding=(1, 4),
                    )
                ),
                norm_f(
                    torch.nn.Conv2d(
                        32,
                        32,
                        (3, 3),
                        padding=(1, 1),
                    )
                ),
            ]
        )
        self.conv_post = norm_f(torch.nn.Conv2d(32, 1, (3, 3), padding=(1, 1)))

    def forward(self, x):
        fmap = []

        x = self.spectrogram(x).unsqueeze(1)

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
            x = F.pad(
                x.float(),
                (pad, pad),
                mode="reflect",
            ).squeeze(1)
            x = torch.stft(
                x,
                n_fft=n_fft,
                hop_length=hop_length,
                win_length=win_length,
                window=torch.ones(win_length, device=x.device, dtype=torch.float32),
                center=False,
                return_complex=True,
            )

            mag = torch.sqrt(x.real.pow(2) + x.imag.pow(2) + 1e-6)  # [B, F, TT]

        return mag
