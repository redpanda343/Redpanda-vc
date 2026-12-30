from contextlib import nullcontext
import math

import torch
import torch.nn.functional as F
from torch.nn.utils import parametrize
from torch.nn.utils.parametrizations import weight_norm
from torch.utils.checkpoint import checkpoint

from rvc.algorithm.commons import get_padding
from rvc.algorithm.residuals import LRELU_SLOPE

if hasattr(torch, "get_autocast_dtype"):
    def _fp16_autocast_active(device_type: str) -> bool:
        return (
            torch.is_autocast_enabled(device_type)
            and torch.get_autocast_dtype(device_type) == torch.float16
        )
else:
    def _fp16_autocast_active(device_type: str) -> bool:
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


def _compile_named(fn, name: str, mode: str):
    fn.__name__ = name
    fn.__code__ = fn.__code__.replace(co_name=name)
    return torch.compile(fn, mode=mode)

ENABLE_V3_MRD = False

MRD_32K_BANDS = ((0.0, 0.1), (0.1, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0))

MRD_32K_LOG1P_RESOLUTIONS = ([512, 64, 320], [1024, 160, 800])
MRD_32K_LOG1P_SCALE = 100.0

COMBD_PQMF_SPECS = (
    (2, 256, 0.25, 10.0),
    (4, 192, 0.13, 10.0),
)

COMBD_LRELU_SLOPE = 0.2
COMBD_BLOCK_SPECS = (
    (
        (1, 16, 11, 1, 1),
        (16, 64, 21, 1, 4),
        (64, 256, 21, 4, 16),
        (256, 1024, 21, 4, 64),
        (1024, 1024, 21, 4, 256),
        (1024, 1024, 5, 1, 1),
    ),
    (
        (1, 16, 7, 1, 1),
        (16, 64, 11, 1, 4),
        (64, 256, 11, 4, 16),
        (256, 1024, 11, 4, 64),
        (1024, 1024, 11, 4, 256),
        (1024, 1024, 5, 1, 1),
    ),
)


class PQMFDownsampler(torch.nn.Module):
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

        idx = torch.arange(self.taps + 1, dtype=torch.float64) - 0.5 * self.taps
        h_proto = self.cutoff_ratio * torch.sinc(self.cutoff_ratio * idx)
        window = torch.kaiser_window(
            self.taps + 1, periodic=False, beta=self.beta, dtype=torch.float64
        )
        h_proto = h_proto * window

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
    return x - x.mean(dim=-1, keepdim=True, dtype=torch.float32).to(x.dtype)


def _remove_subsonic(x: torch.Tensor, kernel_size: int) -> torch.Tensor:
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
    def __init__(
        self,
        checkpointing: bool = False,
        version: str = "v2",
        full_msd: bool = False,
        sample_rate: int = 22000,
        enable_mrd: bool | None = None,
        hybrid_msd: bool | None = None,
    ):
        super().__init__()

        if enable_mrd is None:
            enable_mrd = ENABLE_V3_MRD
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
            resolutions = []
            if enable_mrd:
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
            elif self.sample_rate == 32000:
                periods = [2, 3, 5, 7, 11, 17, 23, 37]
            else:
                periods = [2, 3, 5, 7, 11]

        self.checkpointing = checkpointing
        self._compiled_d_fns = None
        self._compiled_d_combd = None
        self._compiled_g_fns = None
        self._compiled_g_combd = None
        self.use_pqmf_scales = bool(full_msd and self.sample_rate == 32000)
        if hybrid_msd is None:
            hybrid_msd = bool(
                full_msd
                and self.sample_rate == 32000
                and version in ("v2", "v3")
                and not enable_mrd
            )
        self.hybrid_msd = bool(hybrid_msd and full_msd)
        if self.hybrid_msd:
            scales = [
                DiscriminatorS(full_msd=False),
                DiscriminatorS(full_msd=True, subsonic_hp_kernel=281),
                DiscriminatorS(full_msd=True, subsonic_hp_kernel=141),
            ]
        elif full_msd:
            scales = [DiscriminatorS(full_msd=True) for _ in range(3)]
        else:
            scales = [DiscriminatorS()]
        self.num_scales = len(scales)
        self.num_mrd = len(resolutions)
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

    @staticmethod
    def _has_hooks(module: torch.nn.Module) -> bool:
        return bool(module._forward_pre_hooks or module._forward_hooks)

    @staticmethod
    def _get_mrd_spec(d: "DiscriminatorR", audio: torch.Tensor, stft_cache: dict) -> torch.Tensor:
        key = (
            id(audio),
            tuple(d.resolution),
            d.use_hann_window,
            d.normalized_stft,
            audio.requires_grad,
        )
        mag_sq = stft_cache.get(key)
        if mag_sq is None:
            mag_sq = d.stft_mag_sq(audio)
            stft_cache[key] = mag_sq
        return d.mag_sq_to_spec(mag_sq)

    def _run_sub_discriminator(self, d, y, y_hat):
        if self.training and self.checkpointing:
            y_d_r, fmap_r = checkpoint(d, y, use_reentrant=False)
            y_d_g, fmap_g = checkpoint(d, y_hat, use_reentrant=False)
            return y_d_r, y_d_g, fmap_r, fmap_g
        with parametrize.cached():
            y_d_r, fmap_r = d(y)
            y_d_g, fmap_g = d(y_hat)
        return y_d_r, y_d_g, fmap_r, fmap_g

    def _run_combd_sub_discriminator(self, d, y, y_hat, y_hat_inter):
        if self.training and self.checkpointing:
            y_d_r, fmap_r = checkpoint(d, y, use_reentrant=False)
            y_d_g, fmap_g = checkpoint(d, y_hat, use_reentrant=False)
            y_d_i, fmap_i = checkpoint(d, y_hat_inter, use_reentrant=False)
            return y_d_r, y_d_g, y_d_i, fmap_r, fmap_g, fmap_i
        b = y_hat.size(0)
        with parametrize.cached():
            y_d_r, fmap_r = d(y)
            out_fi, fmap_fi = d(torch.cat([y_hat, y_hat_inter], dim=0))
        y_d_g, y_d_i = out_fi.chunk(2, dim=0)
        fmap_g = [t[:b] for t in fmap_fi]
        fmap_i = [t[b:] for t in fmap_fi]
        return y_d_r, y_d_g, y_d_i, fmap_r, fmap_g, fmap_i

    def _active_branch_count(
        self, *, skip_log1p: bool = False, skip_mrd: bool = False
    ) -> int:
        total = len(self.discriminators)
        if skip_mrd:
            return total - (self.num_mrd + self.num_log1p_mrd)
        if skip_log1p and self.num_log1p_mrd > 0:
            return total - self.num_log1p_mrd
        return total

    def compile_submodules(
        self,
        mode: str = "default",
        skip_log1p: bool = False,
        skip_combd_inter: bool = False,
        skip_mrd: bool = False,
    ):
        active_count = self._active_branch_count(
            skip_log1p=skip_log1p, skip_mrd=skip_mrd
        )
        d_fns, g_fns = [], []
        for index, d in enumerate(self.discriminators):
            if index >= active_count:
                d_fns.append(None)
                g_fns.append(None)
                continue
            call = d.forward_spec if isinstance(d, DiscriminatorR) else d

            def d_pair(both, _call=call):
                out, _ = _call(both)
                return out.chunk(2, dim=0)

            def g_pair(r_in, f_in, _call=call):
                with parametrize.cached():
                    yr, fr = _call(r_in)
                    yg, fg = _call(f_in)
                return yr, yg, fr, fg

            d_fns.append(_compile_named(d_pair, f"_compiled_d_disc_{index}", mode))
            g_fns.append(_compile_named(g_pair, f"_compiled_g_disc_{index}", mode))

        self._compiled_d_fns = d_fns
        self._compiled_g_fns = g_fns

        if self.use_pqmf_scales and not skip_combd_inter:
            d_combd, g_combd = [], []
            for scale_idx in range(1, self.num_scales):
                d = self.discriminators[scale_idx]

                def d_triple(tri, _disc=d):
                    out, _ = _disc(tri)
                    return out.chunk(3, dim=0)

                def g_triple(r_in, fake_inter, _disc=d):
                    b = r_in.size(0)
                    with parametrize.cached():
                        yr, fr = _disc(r_in)
                        out_fi, fmap_fi = _disc(fake_inter)
                    yg, yi = out_fi.chunk(2, dim=0)
                    fg = [t[:b] for t in fmap_fi]
                    fi = [t[b:] for t in fmap_fi]
                    return yr, yg, yi, fr, fg, fi

                d_combd.append(
                    _compile_named(d_triple, f"_compiled_d_combd_{scale_idx}", mode)
                )
                g_combd.append(
                    _compile_named(g_triple, f"_compiled_g_combd_{scale_idx}", mode)
                )
            self._compiled_d_combd = d_combd
            self._compiled_g_combd = g_combd
        else:
            self._compiled_d_combd = None
            self._compiled_g_combd = None

    def forward(
        self,
        y,
        y_hat,
        y_hat_intermediates=None,
        full_rate_shift=None,
        return_fmaps: bool = True,
        skip_log1p: bool = False,
        skip_mrd: bool = False,
    ):
        y_d_rs, y_d_gs = [], []
        fmap_rs = [] if return_fmaps else None
        fmap_gs = [] if return_fmaps else None
        active_count = self._active_branch_count(
            skip_log1p=skip_log1p, skip_mrd=skip_mrd
        )

        if full_rate_shift is not None and y.size(-1) > 4:
            shift = int(full_rate_shift)
            full_len = y.size(-1) - 4
            y_full = y[..., shift : shift + full_len].contiguous()
            y_hat_full = y_hat[..., shift : shift + full_len].contiguous()
        else:
            y_full, y_hat_full = y, y_hat

        checkpoint_active = self.training and self.checkpointing
        use_d_batch_cat = (not return_fmaps) and (not checkpoint_active)
        stft_cache = {}

        if use_d_batch_cat:
            both_full = torch.cat([y_full, y_hat_full], dim=0)
            both_raw = (
                both_full
                if (self.use_pqmf_scales and y_full is y and y_hat_full is y_hat)
                else (torch.cat([y, y_hat], dim=0) if self.use_pqmf_scales else None)
            )
            both_scale = both_full

            for i in range(active_count):
                d = self.discriminators[i]
                compiled_d = (
                    self._compiled_d_fns[i]
                    if self._compiled_d_fns is not None
                    else None
                )
                if self.use_pqmf_scales and 0 < i < self.num_scales:
                    pqmf = self.pqmf_scales[i - 1]
                    rf_s = pqmf.trim_edges(pqmf(both_raw))
                    if y_hat_intermediates is not None:
                        inter_s = pqmf.trim_edges(y_hat_intermediates[i - 1])
                        tri = torch.cat([rf_s, inter_s], dim=0)
                        if self._compiled_d_combd is not None:
                            y_d_r, y_d_g, y_d_i = self._compiled_d_combd[i - 1](tri)
                        else:
                            out, _ = d(tri)
                            y_d_r, y_d_g, y_d_i = out.chunk(3, dim=0)
                        y_d_rs.extend((y_d_r, y_d_r))
                        y_d_gs.extend((y_d_g, y_d_i))
                    else:
                        if compiled_d is not None:
                            y_d_r, y_d_g = compiled_d(rf_s)
                        else:
                            out, _ = d(rf_s)
                            y_d_r, y_d_g = out.chunk(2, dim=0)
                        y_d_rs.append(y_d_r)
                        y_d_gs.append(y_d_g)
                    continue

                if 0 < i < self.num_scales:
                    both_scale = self.scale_pool(both_scale)
                elif i == self.num_scales:
                    both_scale = both_full

                if isinstance(d, DiscriminatorR) and not self._has_hooks(d):
                    sp = self._get_mrd_spec(d, both_full, stft_cache)
                    if compiled_d is not None:
                        y_d_r, y_d_g = compiled_d(sp)
                    else:
                        out, _ = d.forward_spec(sp)
                        y_d_r, y_d_g = out.chunk(2, dim=0)
                else:
                    if compiled_d is not None and not self._has_hooks(d):
                        y_d_r, y_d_g = compiled_d(both_scale)
                    else:
                        out, _ = d(both_scale)
                        y_d_r, y_d_g = out.chunk(2, dim=0)
                y_d_rs.append(y_d_r)
                y_d_gs.append(y_d_g)

            return y_d_rs, y_d_gs, None, None

        real, fake = y_full, y_hat_full
        for i in range(active_count):
            d = self.discriminators[i]
            has_hooks = self._has_hooks(d)
            compiled_g = (
                self._compiled_g_fns[i]
                if self._compiled_g_fns is not None
                else None
            )
            if self.use_pqmf_scales and 0 < i < self.num_scales:
                pqmf = self.pqmf_scales[i - 1]
                real_s = pqmf.trim_edges(pqmf(y))
                fake_s = pqmf.trim_edges(pqmf(y_hat))
                if y_hat_intermediates is not None:
                    inter_s = pqmf.trim_edges(y_hat_intermediates[i - 1])
                    if (
                        self._compiled_g_combd is not None
                        and not checkpoint_active
                        and not has_hooks
                    ):
                        y_d_r, y_d_g, y_d_i, fmap_r, fmap_g, fmap_i = (
                            self._compiled_g_combd[i - 1](
                                real_s, torch.cat([fake_s, inter_s], dim=0)
                            )
                        )
                    elif has_hooks:
                        with parametrize.cached():
                            y_d_r, fmap_r = d(real_s)
                            y_d_g, fmap_g = d(fake_s)
                            y_d_i, fmap_i = d(inter_s)
                    else:
                        y_d_r, y_d_g, y_d_i, fmap_r, fmap_g, fmap_i = (
                            self._run_combd_sub_discriminator(
                                d, real_s, fake_s, inter_s
                            )
                        )
                    y_d_rs.extend((y_d_r, y_d_r))
                    y_d_gs.extend((y_d_g, y_d_i))
                    if return_fmaps:
                        fmap_rs.extend((fmap_r, fmap_r))
                        fmap_gs.extend((fmap_g, fmap_i))
                    continue
                if compiled_g is not None and not checkpoint_active and not has_hooks:
                    y_d_r, y_d_g, fmap_r, fmap_g = compiled_g(real_s, fake_s)
                else:
                    y_d_r, y_d_g, fmap_r, fmap_g = self._run_sub_discriminator(
                        d, real_s, fake_s
                    )
                y_d_rs.append(y_d_r)
                y_d_gs.append(y_d_g)
                if return_fmaps:
                    fmap_rs.append(fmap_r)
                    fmap_gs.append(fmap_g)
                continue

            if 0 < i < self.num_scales:
                real, fake = self.scale_pool(real), self.scale_pool(fake)
            elif i == self.num_scales:
                real, fake = y_full, y_hat_full

            if isinstance(d, DiscriminatorR) and not checkpoint_active and not has_hooks:
                sp_r = self._get_mrd_spec(d, y_full, stft_cache)
                sp_g = self._get_mrd_spec(d, y_hat_full, stft_cache)
                if compiled_g is not None:
                    y_d_r, y_d_g, fmap_r, fmap_g = compiled_g(sp_r, sp_g)
                else:
                    with parametrize.cached():
                        y_d_r, fmap_r = d.forward_spec(sp_r)
                        y_d_g, fmap_g = d.forward_spec(sp_g)
            elif compiled_g is not None and not checkpoint_active and not has_hooks:
                y_d_r, y_d_g, fmap_r, fmap_g = compiled_g(real, fake)
            else:
                y_d_r, y_d_g, fmap_r, fmap_g = self._run_sub_discriminator(d, real, fake)
            y_d_rs.append(y_d_r)
            y_d_gs.append(y_d_g)
            if return_fmaps:
                fmap_rs.append(fmap_r)
                fmap_gs.append(fmap_g)

        return y_d_rs, y_d_gs, fmap_rs, fmap_gs


class DiscriminatorS(torch.nn.Module):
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
            weight_norm(torch.nn.Conv1d(in_ch, out_ch, k, stride, padding=k // 2, groups=groups))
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


class CoMBDBlock(torch.nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.convs = torch.nn.ModuleList(
            weight_norm(
                torch.nn.Conv1d(
                    in_ch, out_ch, k, stride, padding=k // 2, groups=groups
                )
            )
            for in_ch, out_ch, k, stride, groups in layers
        )
        out_ch_last = layers[-1][1]
        self.projection_conv = weight_norm(
            torch.nn.Conv1d(out_ch_last, 1, kernel_size=3, stride=1, padding=0)
        )
        self.lrelu = torch.nn.LeakyReLU(COMBD_LRELU_SLOPE, inplace=False)

    def forward(self, x):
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
        x = self.projection_conv(x)
        x = torch.flatten(x, 1, -1)
        return x, fmap


class DiscriminatorP(torch.nn.Module):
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


class CoMBDBlock(torch.nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.convs = torch.nn.ModuleList(
            weight_norm(
                torch.nn.Conv1d(
                    in_ch, out_ch, k, stride, padding=k // 2, groups=groups
                )
            )
            for in_ch, out_ch, k, stride, groups in layers
        )
        out_ch_last = layers[-1][1]
        self.projection_conv = weight_norm(
            torch.nn.Conv1d(out_ch_last, 1, kernel_size=3, stride=1, padding=0)
        )
        self.lrelu = torch.nn.LeakyReLU(COMBD_LRELU_SLOPE, inplace=False)

    def forward(self, x):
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
        x = self.projection_conv(x)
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

    def forward_spec(self, spec: torch.Tensor):
        fmap = []
        fp16_guard = _fp16_autocast_active(spec.device.type)
        ctx = (
            torch.amp.autocast(spec.device.type, enabled=False)
            if fp16_guard
            else nullcontext()
        )
        with ctx:
            spec = spec.to(self.conv_post.bias.dtype)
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

    def forward(self, x):
        spec = self.spectrogram(x).unsqueeze(1)
        return self.forward_spec(spec)

    def stft_mag_sq(self, x: torch.Tensor) -> torch.Tensor:
        n_fft, hop_length, win_length = self.resolution
        pad = int((n_fft - hop_length) / 2)
        with torch.amp.autocast(x.device.type, enabled=False):
            x = _remove_dc(x.float())
            x = F.pad(
                x,
                (pad, pad),
                mode="reflect",
            ).squeeze(1)
            stft = torch.stft(
                x,
                n_fft=n_fft,
                hop_length=hop_length,
                win_length=win_length,
                window=self.window.to(device=x.device, dtype=torch.float32),
                center=False,
                normalized=self.normalized_stft,
                return_complex=True,
            )
            return stft.real.pow(2) + stft.imag.pow(2)

    def mag_sq_to_spec(self, mag_sq: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(mag_sq.device.type, enabled=False):
            eps = 1e-9 if self.log1p_scale > 0.0 else 1e-6
            mag = torch.sqrt(mag_sq + eps)
            if self.log1p_scale > 0.0:
                mag = torch.log1p(self.log1p_scale * mag)
            return mag.unsqueeze(1)

    def spectrogram(self, x):
        return self.mag_sq_to_spec(self.stft_mag_sq(x)).squeeze(1)
