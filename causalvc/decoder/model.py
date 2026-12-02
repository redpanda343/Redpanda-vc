"""Causal source-filter decoder: content + pitch + loudness + speaker -> 48 kHz audio.

Every layer only looks backwards, so the waveform it produces for a frame is
final as soon as that frame's features exist: streamed output equals whole-file
output, whatever the block size. The decoder itself adds no lookahead.

Frame clock is 100 Hz (480 samples). Content arrives at 50 Hz and is repeated.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
import torchaudio
from torch.nn.utils.parametrizations import weight_norm

SR = 48000
FRAME = 480  # samples per 100 Hz frame


def min_phase_lpf(cutoff: float, taps: int = 16, beta: float = 7.0) -> torch.Tensor:
    """Causal minimum-phase FIR low-pass filter (`cutoff` in 0..1 of Nyquist) via Fejér-Riesz
    spectral factorization of a lifted (2 * taps - 1) Kaiser sinc prototype. Exact support `taps`
    (zero post-truncation Gibbs passband crater), returned in Conv1d correlation order."""
    n_lin = 2 * taps - 1
    m = torch.arange(n_lin, dtype=torch.float64) - (taps - 1)
    h = cutoff * torch.sinc(cutoff * m)
    b_t = torch.tensor(beta, dtype=torch.float64)
    w = torch.i0(b_t * torch.sqrt((1.0 - (m / max(1, taps - 1)) ** 2).clamp_min(0.0))) / torch.i0(b_t)
    hw = h * w
    n_fft = max(4096, 1 << (2 * taps).bit_length())
    padded = torch.cat([hw, torch.zeros(n_fft - n_lin, dtype=torch.float64)])
    H_real = torch.fft.fft(torch.roll(padded, -(taps - 1))).real
    H_pos = (H_real - H_real.min().clamp_max(0.0) + 1e-8)
    H_pos = H_pos / H_pos[0]
    cep = torch.fft.ifft(0.5 * torch.log(H_pos)).real
    win = torch.zeros(n_fft, dtype=torch.float64)
    win[0] = win[n_fft // 2] = 1.0
    win[1 : n_fft // 2] = 2.0
    mp = torch.fft.ifft(torch.exp(torch.fft.fft(cep * win))).real[:taps]
    return (mp / mp.sum()).flip(0).float()


class CausalLPF(nn.Module):
    """Fixed causal depthwise low-pass filter for suppressing transposed-conv mirror images."""

    def __init__(self, channels: int, cutoff: float, taps: int = 16, beta: float = 7.0):
        super().__init__()
        self.channels, self.pad = channels, taps - 1
        h = min_phase_lpf(cutoff, taps=taps, beta=beta)
        self.register_buffer("weight", h[None, None, :].repeat(channels, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv1d(x, self.weight.to(x.dtype), padding=self.pad, groups=self.channels)[..., : x.shape[-1]]


def _snake_fwd_eager(x: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    wd = torch.float64 if x.dtype == torch.float64 else torch.float32
    xf = x.to(wd)
    ac = a.to(wd).clamp(-6.0, 6.0).exp()
    ib = (-b.to(wd).clamp(-6.0, 6.0)).exp()
    return (xf + ib * torch.sin(ac * xf).pow(2)).to(x.dtype)


def _snake_bwd_eager(grad_out: torch.Tensor, x: torch.Tensor, a: torch.Tensor, b: torch.Tensor):
    wd = torch.float64 if x.dtype == torch.float64 else torch.float32
    xf, go = x.to(wd), grad_out.to(wd)
    af, bf = a.to(wd), b.to(wd)
    ac = af.clamp(-6.0, 6.0).exp()
    ib = (-bf.clamp(-6.0, 6.0)).exp()
    ax = ac * xf
    s = torch.sin(ax)
    sc2 = torch.sin(2.0 * ax)
    gx = (go * (1.0 + ib * ac * sc2)).to(x.dtype)
    ma = ((af > -6.0) & (af < 6.0)).to(wd)
    mb = ((bf > -6.0) & (bf < 6.0)).to(wd)
    ga = (go * (ib * ac * xf * sc2)).sum(dim=(0, 2), keepdim=True) * ma
    gb = -(go * (ib * s * s)).sum(dim=(0, 2), keepdim=True) * mb
    return gx, ga.to(a.dtype), gb.to(b.dtype)


_SNAKE_FUSED: tuple | None = None
_SNAKE_FUSED_OK: bool = True


def _can_use_triton() -> bool:
    """Whether TorchInductor/Triton kernel fusion is safe to use on this platform."""
    import os
    import sys

    if sys.platform == "win32" and os.environ.get("CAUSALVC_SNAKE_COMPILE") != "1":
        return False
    try:
        from torch._inductor.utils import has_triton

        return bool(has_triton())
    except Exception:
        return False


def _get_snake_fused():
    global _SNAKE_FUSED, _SNAKE_FUSED_OK
    if not _SNAKE_FUSED_OK:
        return None
    if _SNAKE_FUSED is None:
        if not _can_use_triton():
            _SNAKE_FUSED_OK = False
            return None
        try:
            _SNAKE_FUSED = (torch.compile(_snake_fwd_eager), torch.compile(_snake_bwd_eager))
        except Exception:
            _SNAKE_FUSED_OK = False
            return None
    return _SNAKE_FUSED


class _SnakeBetaFn(torch.autograd.Function):
    """Memory-lean & Triton-fused autograd for SnakeBeta: saves only x (in x.dtype, e.g. bf16)
    and fuses all elementwise trig ops into a single kernel (~8x lower VRAM, ~3x faster step time).
    Falls back cleanly to eager PyTorch on Windows or when Triton is unavailable."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        global _SNAKE_FUSED, _SNAKE_FUSED_OK
        ctx.save_for_backward(x, a, b)
        if x.is_cuda and x.dtype != torch.float64:
            fused = _get_snake_fused()
            if fused is not None:
                try:
                    return fused[0](x, a, b)
                except Exception:
                    _SNAKE_FUSED = None
                    _SNAKE_FUSED_OK = False
        return _snake_fwd_eager(x, a, b)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        global _SNAKE_FUSED, _SNAKE_FUSED_OK
        x, a, b = ctx.saved_tensors
        if x.is_cuda and x.dtype != torch.float64:
            fused = _get_snake_fused()
            if fused is not None:
                try:
                    return fused[1](grad_out, x, a, b)
                except Exception:
                    _SNAKE_FUSED = None
                    _SNAKE_FUSED_OK = False
        return _snake_bwd_eager(grad_out, x, a, b)


class SnakeBeta(nn.Module):
    """Periodic C^inf nonlinearity x + exp(-b) * sin^2(exp(a) * x) (BigVGAN), computed in float32."""

    def __init__(self, channels: int):
        super().__init__()
        self.a = nn.Parameter(torch.zeros(1, channels, 1))
        self.b = nn.Parameter(torch.zeros(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if torch.is_grad_enabled() and (x.requires_grad or self.a.requires_grad or self.b.requires_grad):
            return _SnakeBetaFn.apply(x, self.a, self.b)
        xf = x.float()
        a = self.a.float().clamp(-6.0, 6.0).exp()
        ib = (-self.b.float().clamp(-6.0, 6.0)).exp()
        return (xf + ib * torch.sin(a * xf).pow(2)).to(x.dtype)


class SoftLeakyReLU(nn.Module):
    """Smooth C^inf LeakyReLU(0.1) with f(0) = 0: strictly monotonic (no periodic overtones),
    native PyTorch/cuDNN (fast on Windows without Triton), and zero trainable parameters."""

    def __init__(self, beta: float = 2.0, slope: float = 0.1):
        super().__init__()
        assert beta > 0.0
        self.beta = float(beta)
        self.slope = float(slope)
        self._offset = math.log(2.0) / self.beta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.slope * x + (1.0 - self.slope) * (F.softplus(x, beta=self.beta) - self._offset)


class AntiAliasAct(nn.Module):
    """Causal 2x polyphase oversampled activation (SnakeBeta, SiLU, SoftLeakyReLU, or LeakyReLU): suppresses nonlinear harmonic folding."""

    def __init__(self, channels: int, taps: int = 16, snake: bool = False, cutoff: float = 0.50, beta: float = 7.0,
                 soft_act: float = 0.0, silu: bool = False):
        super().__init__()
        assert taps % 2 == 0
        self.channels, self.pad_up, self.pad_dn = channels, taps // 2 - 1, taps - 2
        self.snake = bool(snake)
        self.silu = bool(silu)
        self.soft_act = float(soft_act)
        if self.snake:
            self.act: nn.Module | None = SnakeBeta(channels)
        elif self.silu:
            self.act = nn.SiLU()
        elif self.soft_act > 0.0:
            self.act = SoftLeakyReLU(self.soft_act)
        else:
            self.act = None
        h = min_phase_lpf(cutoff, taps=taps, beta=beta)
        up = torch.stack([2.0 * h[1::2], 2.0 * h[0::2]], dim=0)[:, None, :].repeat(channels, 1, 1)
        dn = h[None, None, :].repeat(channels, 1, 1)
        self.register_buffer("w_up", up, persistent=False)
        self.register_buffer("w_dn", dn, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t = x.shape
        u = F.conv1d(x, self.w_up.to(x.dtype), padding=self.pad_up, groups=c)[..., :t].view(b, c, 2, t).transpose(2, 3).reshape(b, c, 2 * t)
        u = self.act(u) if self.act is not None else F.leaky_relu(u, 0.1)
        return F.conv1d(u, self.w_dn.to(u.dtype), stride=2, padding=self.pad_dn, groups=c)[..., :t]


class CConv(nn.Module):
    """Causal 1-D convolution (pads on the left only)."""

    def __init__(self, cin: int, cout: int, k: int, dilation: int = 1, groups: int = 1, norm: bool = True, ahead: int = 0):
        super().__init__()
        self.pad, self.ahead = (k - 1) * dilation, ahead  # `ahead` extra taps look at future steps
        conv = nn.Conv1d(cin, cout, k + ahead, dilation=dilation, groups=groups)
        self.conv = weight_norm(conv) if norm else conv

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.pad, self.ahead)))


class CUp(nn.Module):
    """Causal upsampler: output hop t depends on frames t-1 and t.
    `linear=True` uses exact causal linear frame interpolation + CConv(3) (zero 100 Hz checkerboard ripple,
    zero extra LPF delay); `antialias=True` on transposed convs applies a stride-scaled Fejér-Riesz LPF."""

    def __init__(self, cin: int, cout: int, stride: int, antialias: bool = False, linear: bool = False, strong: bool = False,
                 keep: float = 0.0):
        """`keep` (strong filter only): the low-pass passes at least this share of the output Nyquist, so a
        4x upsampler can keep its first image band (3-5.7 kHz from 6 kHz) and block only the ones above."""
        super().__init__()
        assert 0.0 <= keep < 1.0 and (not keep or (antialias and strong and not linear))
        self.stride = stride
        self.linear = bool(linear)
        if self.linear:
            ramp = (torch.arange(1, stride + 1, dtype=torch.float32) / float(stride))[None, None, :, None]
            self.register_buffer("ramp", ramp, persistent=False)
            self.conv = None
            self.post_conv = CConv(cin, cout, 3)
            self.lpf = None
        else:
            self.conv = weight_norm(nn.ConvTranspose1d(cin, cout, 2 * stride, stride))
            self.post_conv = None
            if not antialias:
                self.lpf = None
            elif strong:  # see STRONG_AA
                self.lpf = CausalLPF(cout, max(0.95 / float(stride), keep), taps=max(48, 16 * stride), beta=14.0)
            else:
                self.lpf = CausalLPF(cout, 1.0 / float(stride), taps=max(16, 6 * stride), beta=7.0)

    def upsample_linear(self, x: torch.Tensor, z: torch.Tensor | None = None) -> torch.Tensor:
        """z [B, C, T + 1] (or zero-padded x when z is None) -> [B, C, T * stride]."""
        if z is None:
            z = F.pad(x, (1, 0))
        w = self.ramp.to(z.dtype)
        y = z[:, :, :-1].unsqueeze(2) * (1.0 - w) + z[:, :, 1:].unsqueeze(2) * w
        return y.transpose(2, 3).reshape(z.shape[0], z.shape[1], (z.shape[2] - 1) * self.stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.linear:
            return self.post_conv(self.upsample_linear(x))
        y = self.conv(x)[..., : x.shape[-1] * self.stride]
        return self.lpf(y) if self.lpf is not None else y


#: `aa_filter=2`: the anti-aliasing filters (2x activations and the upsamplers' low-pass) reach
#: 50-70 dB of attenuation just past their band instead of 7-35 dB. Minimum-phase factoring halves
#: a prototype's attenuation in dB, so the default (beta 7, 16 taps) bottoms out near -35 dB: the
#: hidden channels' images and folded harmonics stay audible as the "RVC" aliasing.
#: `aa_filter=3` also oversamples the Snake before each audio-rate upsampler, which otherwise runs
#: at its stage's own rate (about 5 dB less folding at 8-12 kHz, 0.2 ms more delay).
STRONG_AA = {"taps": 48, "cutoff": 0.46, "beta": 14.0}


class ResBlock(nn.Module):
    def __init__(self, ch: int, k: int, dilations: tuple[int, ...] = (1, 3, 5), antialias: bool = False, snake: bool = False,
                 strong: bool = False, soft_act: float = 0.0, silu: bool = False):
        super().__init__()
        self.c1 = nn.ModuleList(CConv(ch, ch, k, d) for d in dilations)
        self.c2 = nn.ModuleList(CConv(ch, ch, k, 1) for _ in dilations)
        aa = STRONG_AA if strong else {}
        self.a1 = nn.ModuleList(AntiAliasAct(ch, snake=snake, soft_act=soft_act, silu=silu, **aa) for _ in dilations) if antialias else None
        self.a2 = nn.ModuleList(AntiAliasAct(ch, snake=snake, soft_act=soft_act, silu=silu, **aa) for _ in dilations) if antialias else None
        self.s1 = nn.ModuleList(SnakeBeta(ch) for _ in dilations) if (snake and not antialias) else None
        self.s2 = nn.ModuleList(SnakeBeta(ch) for _ in dilations) if (snake and not antialias) else None
        if not antialias and not snake:
            self.soft: nn.Module | None = nn.SiLU() if silu else (SoftLeakyReLU(soft_act) if soft_act > 0.0 else None)
        else:
            self.soft = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.a1 is not None:
            for c1, c2, a1, a2 in zip(self.c1, self.c2, self.a1, self.a2):
                x = x + c2(a2(c1(a1(x))))
            return x
        if self.s1 is not None:
            for c1, c2, s1, s2 in zip(self.c1, self.c2, self.s1, self.s2):
                x = x + c2(s2(c1(s1(x))))
            return x
        if self.soft is not None:
            for c1, c2 in zip(self.c1, self.c2):
                x = x + c2(self.soft(c1(self.soft(x))))
            return x
        for c1, c2 in zip(self.c1, self.c2):
            x = x + c2(F.leaky_relu(c1(F.leaky_relu(x, 0.1)), 0.1))
        return x


class NextBlock(nn.Module):
    """Causal ConvNeXt block with a speaker-dependent shift."""

    def __init__(self, dim: int, spk: int, k: int = 7, ahead: int = 0):
        super().__init__()
        self.dw = CConv(dim, dim, k, groups=dim, norm=False, ahead=ahead)
        self.norm = nn.LayerNorm(dim)
        self.fc1, self.fc2 = nn.Linear(dim, 3 * dim), nn.Linear(3 * dim, dim)
        self.cond = nn.Linear(spk, dim)

    def forward(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:  # x [B, C, T], g [B, S]
        y = self.dw(x).transpose(1, 2) + self.cond(g)[:, None]
        y = self.fc2(F.gelu(self.fc1(self.norm(y))))
        return x + y.transpose(1, 2)


AP_FFT = 2048
AP_LOOKBACK = AP_FFT - FRAME  # 1568 samples (32.7 ms): causal lead samples for 2048-pt STFT
_AP_BUFS: dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor]] = {}


def _ap_buffers(device: torch.device, n_fft: int = AP_FFT) -> tuple[torch.Tensor, torch.Tensor]:
    key = (str(device), n_fft)
    bufs = _AP_BUFS.get(key)
    if bufs is None:
        win = torch.hann_window(n_fft, device=device, dtype=torch.float32)
        k = torch.arange(1, int(SR / 2 / 50) + 1, device=device, dtype=torch.float32)  # every harmonic of 50 Hz up
        bufs = (win, k)
        _AP_BUFS[key] = bufs
    return bufs


def aperiodicity(wav48: torch.Tensor, f0: torch.Tensor, n_fft: int = AP_FFT, causal: bool = False,
                 edges: tuple[float, ...] | None = None, clamp: bool = True, prepadded: bool = False) -> torch.Tensor:
    """How breathy each of Source's 4 bands (0-4, 4-8, 8-16, 16-24 kHz) is, per 10 ms frame: [B, N] at
    48 kHz and F0 [B, T] (Hz, 0 unvoiced) -> [B, T, 4] in 0..1, 1 where unvoiced. `edges`: other bands.

    Per band, the mean power midway between harmonics over the mean peak power at them (the
    strongest of 3 bins). For white noise that ratio is 1 / (1 + 1/2 + 1/3), so it is scaled by
    1.833 to read 1 on pure noise and 0 on clean harmonics. Frame t is centred on sample 480 t,
    like the pitch frames; 2048 points resolve the harmonics of voices above about 90 Hz.
    `causal`: frame t's window ends where frame t does (sample 480 (t + 1)) instead, so a stream can
    measure it as each frame arrives (when `prepadded=True`, `wav48` already carries `n_fft - FRAME`
    lead samples). `clamp=False` leaves voiced values above 1 as they are (a loss on output that is
    noisier than the target keeps its gradient there)."""
    win, k = _ap_buffers(wav48.device, n_fft)
    with torch.autocast(wav48.device.type, enabled=False):
        if causal:
            x = wav48.float() if prepadded else F.pad(wav48.float(), (n_fft - FRAME, 0))
            spec = torch.fft.rfft(x.unfold(1, n_fft, FRAME) * win, dim=-1).abs().pow(2)  # [B, T', F]
        else:
            spec = torch.stft(wav48.float(), n_fft, FRAME, window=win, return_complex=True).abs().pow(2).transpose(1, 2)
    t = min(spec.shape[1], f0.shape[1])
    spec, f = spec[:, :t], f0[:, :t].float()  # [B, T, F]
    nbins = spec.shape[-1]
    hz = SR / n_fft
    fs = f.clamp_min(50.0)[..., None]
    centre = k * fs  # [B, T, K]
    valid = centre < SR / 2 - 2 * fs
    idx = (centre / hz).round().long().clamp(1, nbins - 2)
    peak = torch.stack([spec.gather(-1, idx + d) for d in (-1, 0, 1)]).amax(0)
    mid = spec.gather(-1, ((centre + 0.5 * fs) / hz).round().long().clamp(0, nbins - 1))
    out = []
    edges = Source.EDGES if edges is None else edges
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (valid & (centre >= lo) & (centre < hi)).float()
        ratio = (mid * m).sum(-1) / (peak * m).sum(-1).clamp_min(1e-12)
        ap = (1.8333 * ratio).clamp(0.0, 1.0) if clamp else 1.8333 * ratio
        out.append(torch.where(m.sum(-1) > 0, ap, torch.ones_like(ap)))
    ap = torch.stack(out, -1)
    return torch.where((f > 0)[..., None], ap, torch.ones_like(ap))


BREATH_TAPS = 511  # causal Kaiser bandpass FIR length for streaming breath noise (~10.6 ms, -72 dB stopband)


def _breath_fir_bank(edges: tuple[float, ...], taps: int = BREATH_TAPS, beta: float = 7.0) -> torch.Tensor:
    """[aper, 1, taps] unit-L2-norm Kaiser bandpass FIR per breath band for click-free streaming noise."""
    mid = (taps - 1) // 2
    m = torch.arange(taps, dtype=torch.float64) - mid
    b = torch.tensor(beta, dtype=torch.float64)
    w = torch.i0(b * torch.sqrt((1.0 - (m / max(1, mid)) ** 2).clamp_min(0.0))) / torch.i0(b)
    kernels = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        c_hi, c_lo = 2.0 * hi / SR, 2.0 * lo / SR
        h = (c_hi * torch.sinc(c_hi * m) - c_lo * torch.sinc(c_lo * m)) * w
        kernels.append((h / h.pow(2).sum().sqrt().clamp_min(1e-12)).float())
    return torch.stack(kernels, dim=0)[:, None, :]


class CausalConvNeXt2d(nn.Module):
    """ConvNeXt block on a spectrogram [B, C, T, F]: depthwise kt x kf conv that looks only at past and
    present frames (time padded on the left), LayerNorm over channels, pointwise MLP, layer scale."""

    def __init__(self, ch: int, hidden: int, kt: int = 7, kf: int = 7):
        super().__init__()
        self.kt, self.kf = kt, kf
        self.dw = nn.Conv2d(ch, ch, (kt, kf), padding=(0, kf // 2), groups=ch)
        self.norm = nn.LayerNorm(ch)
        self.pw1, self.pw2 = nn.Linear(ch, hidden), nn.Linear(hidden, ch)
        self.scale = nn.Parameter(torch.full((ch,), 0.1))

    def body(self, x: torch.Tensor) -> torch.Tensor:
        """x already holds kt - 1 frames of history in front: [B, C, T + kt - 1, F] -> [B, C, T, F] update."""
        y = self.dw(x).permute(0, 2, 3, 1)
        y = self.pw2(F.gelu(self.pw1(self.norm(y)))) * self.scale
        return y.permute(0, 3, 1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = F.pad(x, (0, 0, self.kt - 1, 0))
        if self.training and torch.is_grad_enabled():  # [B, C, T, F] maps are large: recompute in backward
            return x + torch.utils.checkpoint.checkpoint(self.body, z, use_reentrant=False)
        return x + self.body(z)


class SpecVocoder(nn.Module):
    """Wavehax-style vocoder (arXiv 2411.06807): the excitation's complex spectrogram (every Source
    channel, real and imaginary) plus the hidden features become a [C, T, F] map that causal 2D ConvNeXt
    blocks refine. Unlike Wavehax, the head does not write the spectrum itself: it predicts a complex gain
    per bin for each excitation channel and sums the filtered channels. Filtering keeps the source's
    harmonics and their phase from frame to frame, so the output follows the pitch from the start (a
    directly written spectrum, or a free term added to the filtered one, came out as fixed tones at the
    bins' own frequencies). Noise has a channel of its own: white noise at a fixed level with a real
    (phase-free, non-negative) gain, so breathiness can rise without raising the harmonics (the Source's noise sits
    30 dB under them in vowels, in the same channels). With `lifter_ms`, every gain is smoothed across
    frequency (its impulse response limited to +-lifter_ms, tapered), so no frame's filter rings past its
    window and wraps around: that wrap, and frames that disagree, flutter at the 100 Hz frame rate. That
    lifter is symmetric, so a trained filter rings about as much before each pulse as after it (zero
    phase, which no vocal tract does). With `minphase_ms`, each excitation channel's gain keeps its
    magnitude but takes minimum phase (real cepstrum, folded), tapered to one side over that many ms:
    the filter rings only after the pulse. With `causal_ms` instead, each excitation channel's impulse
    response keeps its own sign and phase but only its lags 0..causal_ms (tapered): nothing before the
    pulse, without forcing minimum phase. The noise channel's gain stays real. The
    result is turned into audio by overlap-add. No upsampling stack and no time-domain nonlinearity, so
    nothing can alias.

    `sr` (24, 32 or 48 kHz) is the rate it works at: the excitation is resampled down to it and the output
    back up to 48 kHz, empty above sr / 2. The hop stays 10 ms (`sr // 100` samples). Frame t's window
    covers that rate's samples [(t - 1) * hop, (t + 1) * hop) (sqrt-Hann, 50 % overlap, so the windows'
    product sums to exactly 1). Hop t of the output is finished by frame t + 1: a stream emits it one
    frame later than the time-domain decoder."""

    #: Kaiser sinc resampling, about 80 dB down past Nyquist; reaches 16 samples of the lower rate each way
    #: (0.5 ms at 32 kHz), which a stream adds as lookahead.
    RESAMPLE = dict(lowpass_filter_width=16, rolloff=0.94, resampling_method="sinc_interp_kaiser", beta=14.77)

    NOISE = 0.1 / 3  # the Source's unvoiced noise level

    def __init__(self, n_exc: int, dim: int, spk_dim: int, ch: int = 64, blocks: int = 8, kt: int = 7, kf: int = 7,
                 sr: int = SR, lifter_ms: float = 0.0, minphase_ms: float = 0.0,
                 causal_ms: float = 0.0):
        super().__init__()
        assert sr in (24000, 32000, 48000)
        self.sr, self.hop = sr, sr // 100
        self.win = 2 * self.hop
        self.bins = self.win // 2 + 1
        self.register_buffer("window", torch.hann_window(self.win, periodic=True).sqrt(), persistent=False)
        self.lifter_ms = float(lifter_ms)
        if self.lifter_ms > 0:
            taps = self.lifter_ms * sr / 1000.0
            k = torch.arange(self.win, dtype=torch.float32)
            dist = torch.minimum(k, self.win - k)  # circular: negative lags sit at the end
            lw = torch.where(dist < taps, torch.cos(0.5 * math.pi * dist / taps) ** 2, torch.zeros_like(dist))
            self.register_buffer("lifter", lw, persistent=False)
        else:
            self.lifter = None
        self.minphase_ms = float(minphase_ms)
        if self.minphase_ms > 0:
            taps = self.minphase_ms * sr / 1000.0
            k = torch.arange(self.win, dtype=torch.float32)
            one = torch.where(k < taps, torch.cos(0.5 * math.pi * k / taps) ** 2, torch.zeros_like(k))
            one[self.win // 2 :] = 0.0  # causal: nothing at negative lags
            fold = torch.zeros(self.win)
            fold[0], fold[1 : self.win // 2], fold[self.win // 2] = 1.0, 2.0, 1.0
            self.register_buffer("mp_taper", one, persistent=False)
            self.register_buffer("mp_fold", fold, persistent=False)
        else:
            self.mp_taper = self.mp_fold = None
        self.causal_ms = float(causal_ms)
        assert not (self.minphase_ms > 0 and self.causal_ms > 0), "minphase_ms and causal_ms are alternatives"
        if self.causal_ms > 0:
            taps = self.causal_ms * sr / 1000.0
            k = torch.arange(self.win, dtype=torch.float32)
            one = torch.where(k < taps, torch.cos(0.5 * math.pi * k / taps) ** 2, torch.zeros_like(k))
            one[self.win // 2 :] = 0.0
            self.register_buffer("causal_taper", one, persistent=False)
        else:
            self.causal_taper = None
        n_exc = n_exc + 1  # plus the noise channel (last)
        self.cond_map = nn.Conv1d(dim, self.bins, 1)  # the hidden features as one more input channel per bin
        self.inp = nn.Conv2d(2 * n_exc + 1, ch, 1)
        self.cond = nn.Linear(dim, ch)  # and as a per-frame bias on every bin
        self.spk = nn.Linear(spk_dim, ch)
        self.reg = nn.Linear(2, ch)
        self.blocks = nn.ModuleList(CausalConvNeXt2d(ch, 2 * ch, kt, kf) for _ in range(blocks))
        self.norm = nn.LayerNorm(ch)
        self.n_exc = n_exc
        self.out = nn.Linear(ch, 2 * n_exc - 1)  # complex gain per excitation channel, a real one for noise
        nn.init.normal_(self.out.weight, std=1e-3), nn.init.zeros_(self.out.bias)

    def down(self, x: torch.Tensor) -> torch.Tensor:
        """48 kHz -> this vocoder's rate."""
        return x if self.sr == SR else torchaudio.functional.resample(x.float().contiguous(), SR, self.sr, **self.RESAMPLE)

    def up(self, x: torch.Tensor) -> torch.Tensor:
        """This vocoder's rate -> 48 kHz."""
        return x if self.sr == SR else torchaudio.functional.resample(x.float().contiguous(), self.sr, SR, **self.RESAMPLE)

    def analyse(self, e: torch.Tensor, hist: torch.Tensor | None = None) -> torch.Tensor:
        """e [B, C, T * hop] at this vocoder's rate (after `hist` [B, C, hop], zeros if None) -> [B, 2C, T, F]
        (real, imaginary)."""
        with torch.autocast(e.device.type, enabled=False):
            e = e.float()
            z = torch.cat([e.new_zeros(*e.shape[:2], self.hop) if hist is None else hist.float(), e], dim=-1)
            fr = z.unfold(-1, self.win, self.hop) * self.window  # [B, C, T, win]
            X = torch.fft.rfft(fr, dim=-1) / math.sqrt(self.win)
            return torch.cat([X.real, X.imag], dim=1)

    def spectrum(self, X: torch.Tensor, h: torch.Tensor, g: torch.Tensor, reg: torch.Tensor | None, step=None) -> torch.Tensor:
        """X [B, 2C, T, F], h [B, D, T] -> complex frames [B, T, F]. `step(i, x)` replaces block i's call
        (streaming keeps each block's time history)."""
        x = torch.cat([X.to(h.dtype), self.cond_map(h)[:, None].transpose(2, 3)], dim=1)
        x = self.inp(x)
        bias = self.cond(h.transpose(1, 2)) + self.spk(g)[:, None]
        if reg is not None:
            bias = bias + self.reg(reg.to(bias.dtype))
        x = x + bias.transpose(1, 2)[..., None]
        for i, b in enumerate(self.blocks):
            x = b(x) if step is None else step(i, x)
        y = self.out(self.norm(x.permute(0, 2, 3, 1))).float()  # [B, T, F, 2n - 1]
        n = self.n_exc
        with torch.autocast(y.device.type, enabled=False):
            Xf = X.float()
            E = torch.complex(Xf[:, :n], Xf[:, n:]).permute(0, 2, 3, 1)  # [B, T, F, n]
            # The noise gain is a magnitude: a sign that flips between frames would cancel in the crossfade.
            re = torch.cat([y[..., : n - 1], y[..., n - 1 : n].abs()], dim=-1)  # the noise channel is last
            gain = torch.complex(re, F.pad(y[..., n:], (0, 1)))  # and its imaginary part is 0
            if self.lifter is not None:
                ir = torch.fft.irfft(gain, n=self.win, dim=2) * self.lifter[:, None]
                gain = torch.fft.rfft(ir, dim=2)
            if self.mp_taper is not None:
                gain = torch.cat([self.min_phase(gain[..., : n - 1]), gain[..., n - 1 :]], dim=-1)
            elif self.causal_taper is not None:
                gain = torch.cat([self.causal(gain[..., : n - 1]), gain[..., n - 1 :]], dim=-1)
            return (gain * E).sum(-1)

    def causal(self, gain: torch.Tensor) -> torch.Tensor:
        """Complex gains [..., F (dim 2), C] -> their impulse responses' lags 0..`causal_ms`, tapered."""
        return torch.fft.rfft(torch.fft.irfft(gain, n=self.win, dim=2) * self.causal_taper[:, None], dim=2)

    def min_phase(self, gain: torch.Tensor) -> torch.Tensor:
        """Complex gains [..., F (dim 2), C] -> the same magnitudes with minimum phase, their impulse
        responses tapered over `minphase_ms` after lag 0 and empty before it."""
        logm = torch.log(gain.abs() + 1e-5).clamp(-12.0, 6.0)
        c = torch.fft.irfft(logm, n=self.win, dim=2) * self.mp_fold[:, None]
        mp = torch.exp(torch.fft.rfft(c, dim=2))
        return torch.fft.rfft(torch.fft.irfft(mp, n=self.win, dim=2) * self.mp_taper[:, None], dim=2)

    def synthesise(self, Y: torch.Tensor) -> torch.Tensor:
        """Complex frames [B, T, F] -> overlap-added audio at this vocoder's rate [B, (T + 1) * hop], starting
        one hop before frame 0."""
        with torch.autocast(Y.device.type, enabled=False):
            fr = torch.fft.irfft(Y, n=self.win, dim=-1) * math.sqrt(self.win) * self.window  # [B, T, win]
            b, t, _ = fr.shape
            return F.fold(fr.transpose(1, 2), (1, (t + 1) * self.hop), (1, self.win), stride=(1, self.hop))[:, 0, 0]

    def with_noise(self, e: torch.Tensor) -> torch.Tensor:
        """Append the noise channel to an excitation at this vocoder's rate."""
        return torch.cat([e, torch.randn_like(e[:, :1]) * self.NOISE], dim=1)

    def forward(self, h, g, e, reg=None, hist: bool = False) -> torch.Tensor:
        """e [B, C, T * FRAME] at 48 kHz -> [B, 1, T * FRAME] at 48 kHz; the last hop is missing frame T's
        half (a stream finishes it a frame later). With `hist`, e starts one FRAME earlier: the audio before
        frame 0, which its window covers (training crops pass it instead of zeros)."""
        e = self.with_noise(self.down(e).float())
        past = None
        if hist:
            past, e = e[..., : self.hop], e[..., self.hop :]
        y = self.synthesise(self.spectrum(self.analyse(e, past), h, g, reg))[:, self.hop :]
        return self.up(y)[:, None]


class Source(nn.Module):
    """Harmonic-plus-noise excitation at the sample rate, from frame-rate F0.

    F0 is held for the frame it belongs to; phase is accumulated, so pitch
    steps do not click. Returns [B, harmonics + 1 + bands, N]: the first
    harmonics as separate sines, a voicing flag, then one channel per frequency
    band holding the sum of every harmonic that falls in it (up to Nyquist), so
    the decoder is handed harmonic structure across the whole spectrum.
    """

    EDGES = (0.0, 4000.0, 8000.0, 16000.0, SR / 2)
    MULTIRATE_EDGES = (0.0, 3600.0, 8000.0, 15000.0, 22500.0)
    # Breath bands that split 1-4 kHz (`breath_edges`): over 0-4 kHz the low harmonics swamp the measure, so
    # it reads clean on voiced consonants (v, z, m) and vowels alike; at 2-4 kHz a "v" reads ten times noisier.
    FINE_BREATH_EDGES = (1000.0, 2000.0, 4000.0, 8000.0, 16000.0, SR / 2)
    # High-only breath bands (4-24 kHz): keeps 1-4 kHz harmonics intact on vocal fry and large upward pitch shifts.
    HIGH_BREATH_EDGES = (4000.0, 8000.0, 16000.0, SR / 2)

    def __init__(self, harmonics: int = 8, amp: float = 0.1, noise: float = 0.003, bands: int = 0, glide: bool | str = False,
                 with_f0: bool = False, phase_only: bool = False, aper: int = 0, breath_edges: tuple[float, ...] | None = None,
                 crossfade: bool = False, steady_breath: bool = False):
        super().__init__()
        assert bands in (0, len(self.EDGES) - 1)
        self.breath_edges = tuple(float(e) for e in breath_edges) if breath_edges else self.EDGES
        assert aper in (0, len(self.breath_edges) - 1) and not (aper and phase_only)
        self.h, self.amp, self.noise, self.bands, self.glide = harmonics, amp, noise, bands, glide
        # Breath noise in voiced sound, per band. Without it voiced noise is 30 dB under the harmonics in
        # every band, and the highs come out as clean harmonics with nothing between them: a metallic
        # sound. Two copies of the same noise: at a fixed level (the voice's own breathiness, which the
        # decoder learns), and scaled by the input's aperiodicity there (`aperiodicity`: sighs, laughs).
        # The bands are `breath_edges` (Source's own by default).
        self.aper = aper
        # `crossfade`: where the input is breathy, also turn the harmonics down, per breath band: by
        # sqrt(1 - depth * ap), so a "v" or a sigh is not handed full-strength harmonics that the convs must
        # cancel. The depth of each band is learned and starts at 0 (no change); harmonics below the lowest
        # breath band are never touched. Needs `ap`: without it nothing is turned down.
        assert not crossfade or aper, "crossfade needs breath bands (aper)"
        self.depth = nn.Parameter(torch.zeros(aper)) if crossfade else None
        # `steady_breath`: the breath channels stay at their fixed level and never follow the input's
        # aperiodicity (the scaled copies stay silent). The decoder still learns how much of it a voice's
        # vowels carry, so it has fresh noise to draw on, while a breathy or noisy input cannot push dirt in.
        assert not steady_breath or (aper and not crossfade), "steady breath needs breath bands and no crossfade"
        self.steady_breath = bool(steady_breath)
        if aper:
            self.register_buffer("breath_fir", _breath_fir_bank(self.breath_edges), persistent=False)
        else:
            self.breath_fir = None
        self.last_phase = None  # phase after the last sample, for the next streamed call
        self.last_breath_white = None  # tail of white noise for click-free causal FIR streaming breath
        self.n_in = harmonics + 1 + bands + 2 * aper  # channels the decoder's excitation convs read
        self.with_f0 = with_f0  # append per-sample F0 as a last channel, for per-stage band-limiting
        self.phase_only = phase_only  # return [phase % 1, f0] so each stage synthesizes band-limited harmonics natively
        self.channels = 2 if phase_only else self.n_in + int(with_f0)

    @staticmethod
    def _dirichlet(k: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        """sum_{j=1..k} sin(j * theta), in closed form."""
        half = torch.sin(theta / 2)
        ok = half.abs() > 1e-7
        return torch.where(ok, torch.sin(k * theta / 2) * torch.sin((k + 1) * theta / 2) / torch.where(ok, half, 1.0), 0.0)

    def forward(
        self,
        f0: torch.Tensor,
        phase0: torch.Tensor | None = None,
        prev: torch.Tensor | None = None,
        nxt: torch.Tensor | None = None,
        voicing: torch.Tensor | None = None,
        nxt_v: torch.Tensor | None = None,
        ap: torch.Tensor | None = None,
        prev_ap: torch.Tensor | None = None,
        nxt_ap: torch.Tensor | None = None,
        breath_state: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`ap` [B, T, aper]: the input's aperiodicity per band (`aperiodicity`); without it the breath
        channels are silent, as in a decoder that has none.
        f0 [B, T]; phase0 [B] and prev [B] (the F0 of the frame before) carry a stream across calls;
        nxt [B] is the F0 of the frame after the last one, for glide="next". Optional `voicing` [B, T] in
        0..1 blends harmonic amplitude against breath noise smoothly on half-voiced laughs, sighs and fry.
        `prev_ap` / `nxt_ap` [B, aper] ramp `ap` smoothly across block boundaries; `breath_state`
        [B, aper, BREATH_TAPS - 1] switches `breath()` to a stateful causal FIR filterbank for streaming.
        With `steady_breath` the aperiodicity is ignored: only the fixed-level breath channels sound."""
        if self.steady_breath:
            ap = prev_ap = nxt_ap = None
        f = f0.repeat_interleave(FRAME, dim=1).double()  # [B, N]
        if self.glide == "next":
            # A pitch frame is the pitch at the *start* of its 10 ms (measured on both trackers), so holding
            # it for the frame plays every pitch 5 ms late and in steps. Slide to the next frame's value instead.
            after = torch.cat([f0[:, 1:], f0[:, -1:] if nxt is None else nxt[:, None]], dim=1)
            ramp = torch.arange(FRAME, device=f0.device, dtype=torch.float64) / FRAME
            slide = (f0[..., None] + (after - f0)[..., None] * ramp).flatten(1)
            both = ((after > 0) & (f0 > 0)).repeat_interleave(FRAME, dim=1)
            f = torch.where(both, slide, f)
        elif self.glide:  # slide from the previous frame's pitch (this is 10 ms late; kept for old checkpoints)
            before = torch.cat([f0[:, :1] if prev is None else prev[:, None], f0[:, :-1]], dim=1)
            ramp = torch.arange(1, FRAME + 1, device=f0.device, dtype=torch.float64) / FRAME
            slide = (before[..., None] + (f0 - before)[..., None] * ramp).flatten(1)
            both = ((before > 0) & (f0 > 0)).repeat_interleave(FRAME, dim=1)
            f = torch.where(both, slide, f)
        phase = torch.cumsum(f / SR, dim=1)
        if phase0 is not None:
            phase = phase + phase0[:, None]
        self.last_phase = phase[:, -1] % 1.0
        if voicing is None:
            voiced = (f > 0).float()[:, None]
        else:
            vf = voicing.clamp(0.0, 1.0).float() * (f0 > 0).float()
            if self.glide == "next":
                nv = vf[:, -1:] if nxt_v is None else (nxt_v.clamp(0.0, 1.0).float() * ((f0[:, -1] if nxt is None else nxt) > 0).float())[:, None]
                after_v = torch.cat([vf[:, 1:], nv], dim=1)
                ramp_v = torch.arange(FRAME, device=f0.device, dtype=torch.float32) / FRAME
                v_samp = (vf[..., None] + (after_v - vf)[..., None] * ramp_v).flatten(1)
            else:
                v_samp = vf.repeat_interleave(FRAME, dim=1)
            voiced = (v_samp * (f > 0).float())[:, None]
        if self.phase_only:
            return torch.cat([torch.stack([(phase % 1.0).float(), f.float()], dim=1), voiced], dim=1)
        k = torch.arange(1, self.h + 1, device=f0.device, dtype=torch.float64)[None, :, None]
        sines = torch.sin(2 * math.pi * ((phase[:, None] * k) % 1.0)).float()
        std = voiced * self.noise + (1 - voiced) * self.amp / 3
        level = self._ap_samples(ap, f.shape[1], prev_ap=prev_ap, nxt_ap=nxt_ap) if (self.aper and ap is not None) else None
        gains = self.harmonic_gains(ap, f.shape[1], level=level) if self.depth is not None and ap is not None else None
        if gains is not None:  # each sine takes the gain of the breath band its frequency is in
            fk = f.float()[:, None] * k.float()
            for (lo, hi), g in zip(zip(self.breath_edges[:-1], self.breath_edges[1:]), gains):
                sines = torch.where((fk >= lo) & (fk < hi), sines * g[:, None], sines)
        out = [sines * (f.float()[:, None] * k.float() < SR / 2) * voiced * self.amp]
        if self.bands:
            theta = 2 * math.pi * (phase % 1.0)
            fs = f.clamp_min(1.0)
            cuts = sorted(set(self.EDGES) | (set(self.breath_edges) if gains is not None else set()))
            top = {e: torch.floor(min(e, SR / 2 - 1.0) / fs) for e in cuts}  # harmonics at or below each edge
            dir_ = {e: self._dirichlet(top[e], theta) for e in cuts}
            for lo, hi in zip(self.EDGES[:-1], self.EDGES[1:]):
                inner = [e for e in cuts if lo <= e <= hi]
                band = 0.0
                for a, b in zip(inner[:-1], inner[1:]):  # split at the breath edges, each piece at its band's gain
                    piece = dir_[b] - dir_[a]
                    g = self.band_gain(gains, a, b) if gains is not None else None
                    band = band + (piece if g is None else piece * g.double())
                band = band / (top[hi] - top[lo]).clamp_min(1.0).sqrt()
                out.append(band.float()[:, None] * voiced * self.amp)
        x = torch.cat(out, dim=1)
        x = x + std * torch.randn_like(x)
        out = [x[:, : self.h], voiced, x[:, self.h :]]
        if self.aper:
            out.append(self.breath(ap, voiced, f.shape, level=level, white_hist=breath_state))
        return torch.cat(out + ([f.float()[:, None]] if self.with_f0 else []), dim=1)

    @staticmethod
    def _ap_samples(
        ap: torch.Tensor,
        n: int,
        prev_ap: torch.Tensor | None = None,
        nxt_ap: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """[B, T, aper] -> [B, aper, N]: smooth per-sample aperiodicity without chunk-boundary steps."""
        apf = ap.float()
        if nxt_ap is not None:
            after = torch.cat([apf[:, 1:], nxt_ap.float()[:, None]], dim=1)
            ramp = torch.arange(FRAME, device=ap.device, dtype=torch.float32)[None, None, :, None] / FRAME
            return (apf[:, :, None, :] + (after - apf)[:, :, None, :] * ramp).flatten(1, 2).transpose(1, 2)
        if prev_ap is not None:
            before = torch.cat([prev_ap.float()[:, None], apf[:, :-1]], dim=1)
            ramp = torch.arange(1, FRAME + 1, device=ap.device, dtype=torch.float32)[None, None, :, None] / FRAME
            return (before[:, :, None, :] + (apf - before)[:, :, None, :] * ramp).flatten(1, 2).transpose(1, 2)
        return F.interpolate(apf.transpose(1, 2), size=n, mode="linear", align_corners=False)

    def harmonic_gains(self, ap: torch.Tensor, n: int, level: torch.Tensor | None = None) -> list[torch.Tensor]:
        """Per breath band, [B, N]: how far the harmonics there are turned down (`crossfade`)."""
        if level is None:
            level = self._ap_samples(ap, n)
        return [(1.0 - d * level[:, i]).clamp(1e-4, 4.0).sqrt() for i, d in enumerate(self.depth)]

    def band_gain(self, gains: list[torch.Tensor], lo: float, hi: float) -> torch.Tensor | None:
        """The gain of the breath band holding lo..hi Hz, or None below (or outside) the breath bands."""
        for (a, b), g in zip(zip(self.breath_edges[:-1], self.breath_edges[1:]), gains):
            if a <= lo and hi <= b:
                return g
        return None

    def breath(
        self,
        ap: torch.Tensor | None,
        voiced: torch.Tensor,
        shape: torch.Size,
        level: torch.Tensor | None = None,
        white_hist: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """[B, 2 * aper, N]: noise limited to each band, in voiced sound (unvoiced sound already gets its
        noise from the other channels); first at a fixed level, then the same noise scaled by that band's
        aperiodicity (silent when `ap` is None, e.g. a stream that does not measure it). When `white_hist`
        is given ([B, aper, BREATH_TAPS - 1]), uses a stateful causal Kaiser FIR filterbank so 10 ms blocks
        have zero wraparound or seam clicks and match whole-sequence output."""
        b, n = shape
        if white_hist is not None:
            w = torch.randn(b, self.aper, n, device=voiced.device)
            z = torch.cat([white_hist, w], dim=-1)
            self.last_breath_white = z[..., -(self.breath_fir.shape[-1] - 1) :]
            noise = F.conv1d(z, self.breath_fir.to(z.dtype), groups=self.aper) * voiced * self.amp
        else:
            white = torch.fft.rfft(torch.randn(b, self.aper, n, device=voiced.device), dim=-1)
            fr = torch.fft.rfftfreq(n, 1.0 / SR, device=voiced.device)
            edges = self.breath_edges
            mask = torch.stack([((fr >= lo) & (fr < hi)).float() for lo, hi in zip(edges[:-1], edges[1:])])
            share = mask.mean(-1, keepdim=True).clamp_min(1e-6)  # unit variance per band
            noise = torch.fft.irfft(white * mask / share.sqrt(), n=n, dim=-1) * voiced * self.amp
        if ap is None:
            return torch.cat([noise, torch.zeros_like(noise)], dim=1)
        if level is None:
            level = self._ap_samples(ap, n)
        return torch.cat([noise, noise * level], dim=1)

    def stage_excitation(self, phase_f: torch.Tensor, rate: int, rem: int) -> torch.Tensor:
        """Synthesize band-limited harmonics + Dirichlet bands natively at `rate` Hz (`SR // rem`),
        with a smooth raised-cosine roll-off below Nyquist so zero partials fold."""
        with torch.autocast(phase_f.device.type, enabled=False):
            ph = phase_f[:, 0, rem - 1 :: rem].float()
            f = phase_f[:, 1, rem - 1 :: rem].float()
            voiced = phase_f[:, 2:3, rem - 1 :: rem].float() if phase_f.shape[1] > 2 else (f > 0).float()[:, None]
            k = torch.arange(1, self.h + 1, device=ph.device, dtype=torch.float32)[None, :, None]
            ratio = f[:, None] * k / float(rate)
            win = 0.5 * (1.0 + torch.cos(math.pi * ((ratio - 0.40) / 0.07).clamp(0.0, 1.0)))
            sines = torch.sin(2.0 * math.pi * ((ph[:, None] * k) % 1.0)) * win * voiced * self.amp
            out = [sines]
            if self.bands:
                theta = (2.0 * math.pi * (ph % 1.0)).double()
                fs = f.double().clamp_min(1.0)
                nyq = 0.45 * float(rate)
                top = [torch.floor(min(e, nyq) / fs) for e in self.MULTIRATE_EDGES]
                for lo, hi in zip(top[:-1], top[1:]):
                    band = (self._dirichlet(hi, theta) - self._dirichlet(lo, theta)) / (hi - lo).clamp_min(1.0).sqrt()
                    out.append((band.float() * (hi > lo).float())[:, None] * voiced * self.amp)
            x = torch.cat(out, dim=1)
            std = voiced * self.noise + (1.0 - voiced) * (self.amp / 3.0)
            x = x + std * torch.randn_like(x)
            return torch.cat([x[:, : self.h], voiced, x[:, self.h :]], dim=1)


class Decoder(nn.Module):
    def __init__(
        self,
        n_speakers: int,
        content_dim: int = 768,
        dim: int = 256,
        spk_dim: int = 256,
        blocks: int = 6,
        channels: int = 384,
        rates: tuple[int, ...] = (10, 6, 4, 2),
        kernels: tuple[int, ...] = (3, 7, 11),
        harmonics: int = 8,
        bands: int = 0,
        glide: bool | str = False,
        lookahead: int = 0,
        mel_cond: bool = False,
        exc: str = "full",
        smooth_in: str = "",
        tone: int = 0,
        antialias: bool = False,
        snake: bool = False,
        content_hz: int = 50,
        expressive: bool = False,
        aper: int = 0,
        aa_filter: int = 1,
        causal_aper: bool = False,
        breath_edges: tuple[float, ...] | None = None,
        crossfade: bool = False,
        steady_breath: bool = False,
        soft_act: float = 0.0,
        silu: bool = False,
        aa_ups_only: bool = False,
        aa_res_min_hz: int = 0,
        aa_ups_min_hz: int = 0,
        aa_ups_keep_hz: int = 0,
        vocoder: str = "hifigan",
        spec_ch: int = 64,
        spec_blocks: int = 8,
        spec_sr: int = SR,
        spec_lifter_ms: float = 0.0,
        spec_minphase_ms: float = 0.0,
        spec_causal_ms: float = 0.0,
        rel_env: int = 0,
    ):
        super().__init__()
        assert not aper or (bands == 4 and exc == "bandlimit"), "breath channels need --bands 4 --exc bandlimit"
        self.causal_aper = bool(causal_aper)  # the breath channels' input is measured causally (`aperiodicity`)
        rates = tuple(rates)
        assert math.prod(rates) == FRAME
        assert content_hz in (50, 100)
        self.rates = rates
        self.antialias = bool(antialias)
        self.snake = bool(snake)
        self.silu = bool(silu)
        self.soft_act = float(soft_act)
        self.aa_filter = int(aa_filter)
        self.aa_ups_only = bool(aa_ups_only)
        self.aa_res_min_hz = int(aa_res_min_hz)
        # With aa_ups_only: low-pass only the upsamplers whose output rate is at least this (48000: ups[3]
        # alone, whose 11.4 kHz cutoff sits above the voice band; the lower ones cut into it).
        self.aa_ups_min_hz = int(aa_ups_min_hz)
        assert not self.aa_ups_min_hz or self.aa_ups_only, "aa_ups_min_hz needs aa_ups_only"
        # With aa_ups_only: each low-passed upsampler passes at least up to this (Hz, below its output Nyquist).
        # 5700 lets the 6 -> 24 kHz upsampler keep 3-5.7 kHz (F3/F4) and block only the 6-12 kHz images; one
        # whose own cutoff is already higher (24 -> 48 kHz: 11.4 kHz) is unchanged.
        self.aa_ups_keep_hz = int(aa_ups_keep_hz)
        assert not self.aa_ups_keep_hz or self.aa_ups_only, "aa_ups_keep_hz needs aa_ups_only"
        assert not self.aa_ups_only or (self.antialias and self.aa_filter == 2), "--aa-ups-only needs --antialias --aa-filter 2"
        assert self.aa_res_min_hz >= 0 and (not self.aa_res_min_hz or (self.antialias and self.aa_filter == 2)), (
            "--aa-res-min-hz needs --antialias --aa-filter 2"
        )
        assert not (self.aa_ups_only and self.aa_res_min_hz > 0), "--aa-ups-only and --aa-res-min-hz are mutually exclusive"
        assert vocoder in ("hifigan", "spec")
        self.vocoder = vocoder
        self.content_hz = content_hz
        self.expressive = bool(expressive)
        self.speaker = nn.Embedding(n_speakers, spk_dim)
        self.content = nn.Linear(content_dim, dim)
        self.pitch = nn.Embedding(256, dim)
        self.loud = nn.Linear(1, dim)
        # Optional coarse description of the input's tone per frame (see `tone` below): what content
        # features say least about in non-speech sounds such as laughter. Starts as a no-op.
        self.tone = nn.Linear(tone, dim) if tone else None
        if tone:
            nn.init.zeros_(self.tone.weight), nn.init.zeros_(self.tone.bias)
        # The input's spectral envelope relative to its own running mean (`envelope`, `relative_env`): how the
        # vocal tract moves away from its usual shape (a throat tightening in creak, a larynx rising), without the
        # static tract size that says who is speaking. Starts as a no-op.
        self.rel_env = nn.Linear(rel_env, dim) if rel_env else None
        if rel_env:
            nn.init.zeros_(self.rel_env.weight), nn.init.zeros_(self.rel_env.bias)
        # Continuous log-pitch (32-1400 Hz) + periodicity confidence (0..1) for smooth fry/soprano and register shift.
        self.f0_proj = nn.Linear(2, dim) if self.expressive else None
        self.reg_cond = nn.Linear(2, channels) if self.expressive else None
        if self.expressive:
            nn.init.zeros_(self.f0_proj.weight), nn.init.zeros_(self.f0_proj.bias)
            nn.init.zeros_(self.reg_cond.weight), nn.init.zeros_(self.reg_cond.bias)
        # Diagnostic only: condition on the target's own mel spectrogram (copy-synthesis ceiling).
        self.mel = nn.Linear(128, dim) if mel_cond else None
        if mel_cond:
            nn.init.zeros_(self.mel.weight), nn.init.zeros_(self.mel.bias)
        self.lookahead = lookahead  # 100 Hz frames of future input, one per block from the last
        self.blocks = nn.ModuleList(NextBlock(dim, spk_dim, ahead=int(i >= blocks - lookahead)) for i in range(blocks))
        assert exc in ("full", "bandlimit", "fundamental", "multirate")
        self.exc = exc
        # Conditioning without frame-rate steps: "c" interpolates the 50 Hz content,
        # "p" blends neighbouring pitch buckets, "h" averages each hidden frame with the one before.
        self.smooth_in = smooth_in
        self.source = Source(
            harmonics,
            bands=bands,
            glide=glide,
            with_f0=exc in ("bandlimit", "fundamental"),
            phase_only=(exc == "multirate"),
            aper=aper,
            breath_edges=breath_edges,
            crossfade=crossfade,
            steady_breath=steady_breath,
        )
        self._band_edges = None
        if self.source.bands:
            self.register_buffer("_band_hi", torch.tensor(Source.EDGES[1:], dtype=torch.float32)[None, :, None], persistent=False)
        if self.source.aper:
            self.register_buffer("_breath_hi", torch.tensor(self.source.breath_edges[1:], dtype=torch.float32)[None, :, None],
                                 persistent=False)
        self.stage_rates: list[int] = []
        self.stage_rem: list[int] = []
        if vocoder == "spec":
            assert exc != "multirate", "the spectrogram vocoder takes the full-rate excitation"
            self.spec = SpecVocoder(self.source.n_in, dim, spk_dim, spec_ch, spec_blocks, sr=spec_sr,
                                    lifter_ms=spec_lifter_ms, minphase_ms=spec_minphase_ms,
                                    causal_ms=spec_causal_ms)
            self.pre = self.pre_cond = self.pre_acts = self.post_act = self.post = None
            self.ups, self.src, self.res = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        else:
            self.spec = None
            self.pre = CConv(dim, channels, 7)
            self.pre_cond = nn.Linear(spk_dim, channels)
            # Without Snake, aa_filter 2 also low-passes the audio-rate upsamplers, 3 oversamples the activation
            # before them, and 4 also oversamples the final 48 kHz ResBlocks and post-activation. Fixed filters
            # and parameter-free SoftLeakyReLU keep every weight of a trained v4 decoder intact.
            plain_pre_aa = self.antialias and not self.snake and aa_filter >= 3
            self.pre_acts = nn.ModuleList() if (self.snake or self.silu or plain_pre_aa or self.soft_act > 0.0) else None
            self.ups, self.src, self.res = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
            ch, remaining = channels, FRAME
            for idx, r in enumerate(rates):
                if self.pre_acts is not None:
                    # aa_filter 3+: the activation before each audio-rate upsampler is oversampled too (the
                    # first one works on 100 Hz features, not audio, and stays plain).
                    pre_aa = aa_filter >= 3 and self.antialias and idx > 0
                    if self.snake:
                        self.pre_acts.append(AntiAliasAct(ch, snake=True, **STRONG_AA) if pre_aa else SnakeBeta(ch))
                    elif pre_aa:
                        self.pre_acts.append(AntiAliasAct(ch, soft_act=self.soft_act, silu=self.silu, **STRONG_AA))
                    elif self.silu:
                        self.pre_acts.append(nn.SiLU())
                    else:
                        self.pre_acts.append(SoftLeakyReLU(self.soft_act) if self.soft_act > 0.0 else nn.LeakyReLU(0.1))
                lin_up = self.antialias and (self.snake or self.silu) and idx == 0
                aa_up = (self.antialias and (self.snake or self.silu or aa_filter >= 2) and idx > 0
                         and SR // (remaining // r) >= self.aa_ups_min_hz)
                out_rate = SR // (remaining // r)
                keep = min(0.95, self.aa_ups_keep_hz / (out_rate / 2)) if (aa_up and self.aa_ups_keep_hz) else 0.0
                self.ups.append(CUp(ch, ch // 2, r, antialias=aa_up, linear=lin_up, strong=aa_filter >= 2, keep=keep))
                ch, remaining = ch // 2, remaining // r
                self.stage_rates.append(SR // remaining)
                self.stage_rem.append(remaining)
                aa_res = (
                    self.antialias
                    and not self.aa_ups_only
                    and self.stage_rates[-1] >= self.aa_res_min_hz
                    and (idx < len(rates) - 1 or aa_filter >= 4)
                )
                if exc == "multirate":
                    self.src.append(CConv(self.source.n_in, ch, 3))
                else:
                    # Each output step sees only the excitation of its own hop.
                    self.src.append(nn.Conv1d(self.source.n_in, ch, remaining, remaining))
                self.res.append(nn.ModuleList(ResBlock(ch, k, antialias=aa_res, snake=self.snake, strong=aa_filter >= 2, soft_act=self.soft_act, silu=self.silu) for k in kernels))
            if self.snake:
                self.post_act: nn.Module | None = AntiAliasAct(ch, snake=True, **STRONG_AA) if (self.antialias and aa_filter >= 4) else SnakeBeta(ch)
            elif self.antialias and aa_filter >= 4:
                self.post_act = AntiAliasAct(ch, soft_act=self.soft_act, silu=self.silu, **STRONG_AA)
            elif self.silu:
                self.post_act = nn.SiLU()
            elif self.soft_act > 0.0:
                self.post_act = SoftLeakyReLU(self.soft_act)
            else:
                self.post_act = None
            self.post = CConv(ch, 1, 7)

    @staticmethod
    def pitch_position(f0: torch.Tensor) -> torch.Tensor:
        """Fractional bucket position (1..255) on the same scale as pitch_bucket."""
        mel = 1127.0 * torch.log1p(f0.clamp_min(1.0) / 700.0)
        lo, hi = 1127.0 * math.log1p(50 / 700), 1127.0 * math.log1p(1100 / 700)
        return ((mel - lo) / (hi - lo) * 254 + 1).clamp(1, 255)

    @staticmethod
    def pitch_bucket(f0: torch.Tensor) -> torch.Tensor:
        mel = 1127.0 * torch.log1p(f0 / 700.0)
        lo, hi = 1127.0 * math.log1p(50 / 700), 1127.0 * math.log1p(1100 / 700)
        b = ((mel - lo) / (hi - lo) * 254 + 1).round().clamp(1, 255).long()
        return torch.where(f0 > 0, b, torch.zeros_like(b))

    def pitch_embed(self, f0: torch.Tensor) -> torch.Tensor:
        """Pitch embedding for `f0` [B, T] (discrete buckets, or continuous linear blend when 'p' in smooth_in)."""
        if "p" in self.smooth_in:
            pos = self.pitch_position(f0)
            lo = pos.floor().long().clamp(1, 254)
            w = (pos - lo).clamp(0.0, 1.0).to(self.pitch.weight.dtype)[..., None]
            pe = self.pitch(lo) * (1.0 - w) + self.pitch(lo + 1) * w
            return torch.where((f0 > 0)[..., None], pe, self.pitch(torch.zeros_like(lo)))
        return self.pitch(self.pitch_bucket(f0))

    @staticmethod
    def register_vec(f0: torch.Tensor, voicing: torch.Tensor | None = None) -> torch.Tensor:
        """[..., T] -> [..., T, 2]: continuous log2(f0 / 200 Hz) where voiced, and periodicity in 0..1."""
        active = (f0 > 0).float()
        lf = torch.log2(f0.float().clamp_min(32.0) / 200.0) * active
        v = active if voicing is None else (voicing.float().clamp(0.0, 1.0) * active)
        return torch.stack([lf, v], dim=-1)

    @staticmethod
    def tone_gate(loud: torch.Tensor) -> torch.Tensor:
        """Smooth 0..1 gate over -72..-58 dB so dead air never injects a 0 dB ratio while quiet speech stays steady."""
        return ((loud.float() + 72.0) / 14.0).clamp(0.0, 1.0)

    def features(
        self,
        content: torch.Tensor,
        f0: torch.Tensor,
        loud: torch.Tensor,
        spk: torch.Tensor,
        mel: torch.Tensor | None = None,
        tone: torch.Tensor | None = None,
        content_hz: int | None = None,
        voicing: torch.Tensor | None = None,
        env: torch.Tensor | None = None,
    ):
        """content [B, T/2, C] at 50 Hz (or [B, T, C] at 100 Hz); f0 (Hz, 0 unvoiced) and loud (dB) [B, T]
        at 100 Hz; spk [B]. Returns hidden [B, D, T] and speaker vector."""
        g = self.speaker(spk)
        if (content_hz or self.content_hz) == 100:
            t = min(content.shape[1], f0.shape[1], loud.shape[1])
            x = self.content(content[:, :t])
        else:
            t = min(content.shape[1] * 2, f0.shape[1], loud.shape[1])
            x = self.content(content)
            if "c" in self.smooth_in:  # frame 2i is content i, frame 2i+1 the mean of i and i+1 would need the future: use i-1..i instead
                x = torch.stack([(x + torch.cat([x[:, :1], x[:, :-1]], 1)) / 2, x], dim=2).flatten(1, 2)[:, :t]
            else:
                x = x.repeat_interleave(2, dim=1)[:, :t]
        pe = self.pitch_embed(f0[:, :t])
        x = x + pe + self.loud((loud[:, :t, None] + 40.0) / 20.0)
        if self.f0_proj is not None:
            rv = self.register_vec(f0[:, :t], None if voicing is None else voicing[:, :t]).to(self.f0_proj.weight.dtype)
            x = x + self.f0_proj(rv)
        if self.mel is not None:
            x = x + self.mel(mel[:, :t])
        if self.tone is not None and tone is not None:
            tn = self.tone((tone[:, :t] / 10.0).to(self.tone.weight.dtype))
            if self.expressive:
                tn = tn * self.tone_gate(loud[:, :t])[..., None].to(tn.dtype)
            x = x + tn
        if self.rel_env is not None and env is not None:  # env: relative envelope [B, T, ENV_DIMS] in dB
            e = self.rel_env((env[:, :t] / 10.0).to(self.rel_env.weight.dtype))
            x = x + e * self.tone_gate(loud[:, :t])[..., None].to(e.dtype)
        x = x.transpose(1, 2)
        for block in self.blocks:
            x = block(x, g)
        if "h" in self.smooth_in:
            x = (x + F.pad(x, (1, 0), mode="replicate")[..., :-1]) / 2
        if "g" in self.smooth_in:
            x = gate_hidden(x, f0[:, : x.shape[-1]], loud[:, : x.shape[-1]])
        return x, g

    def generate(self, h: torch.Tensor, g: torch.Tensor, excitation: torch.Tensor, reg: torch.Tensor | None = None,
                 hist: bool = False) -> torch.Tensor:
        """h [B, D, T], excitation [B, C, T * FRAME] -> waveform [B, 1, T * FRAME]. `hist` (spectrogram
        vocoder only): the excitation starts one FRAME before h's first frame."""
        if self.spec is not None:
            e = excitation[:, :-1] if self.source.with_f0 else excitation
            return self.spec(h, g, e, reg, hist=hist)
        assert not hist
        x = self.pre(h) + self.pre_cond(g)[..., None]
        if self.reg_cond is not None and reg is not None:
            x = x + self.reg_cond(reg.to(self.reg_cond.weight.dtype)).transpose(1, 2)
        if self.exc == "multirate":
            for idx, (up, src, res, rate, rem) in enumerate(zip(self.ups, self.src, self.res, self.stage_rates, self.stage_rem)):
                e_i = self.source.stage_excitation(excitation, rate, rem).to(x.dtype)
                xa = self.pre_acts[idx](x) if self.pre_acts is not None else F.leaky_relu(x, 0.1)
                x = up(xa) + src(e_i)
                x = sum(r(x) for r in res) / len(res)
            xp = self.post_act(x) if self.post_act is not None else F.leaky_relu(x, 0.1)
            return torch.tanh(self.post(xp))
        f = None
        if self.exc != "full":
            excitation, f = excitation[:, :-1], excitation[:, -1:]
        for idx, (up, src, res, rate) in enumerate(zip(self.ups, self.src, self.res, self.stage_rates)):
            xa = self.pre_acts[idx](x) if self.pre_acts is not None else F.leaky_relu(x, 0.1)
            x = up(xa) + src(excitation if f is None else self.limit(excitation, f, rate))
            x = sum(r(x) for r in res) / len(res)
        xp = self.post_act(x) if self.post_act is not None else F.leaky_relu(x, 0.1)
        return torch.tanh(self.post(xp))

    def limit(self, e: torch.Tensor, f: torch.Tensor, rate: int) -> torch.Tensor:
        """Drop, where voiced, the excitation partials a stage running at `rate` cannot
        represent: its input conv decimates without a filter, so they would fold back
        as inharmonic components. Uses a smooth cosine fade near Nyquist so pitch glides never pop."""
        h, nb = self.source.h, self.source.bands
        k = torch.arange(1, h + 1, device=e.device, dtype=e.dtype)[None, :, None]
        if self.exc == "bandlimit":
            ratio = f * k / float(rate)
            win = 0.5 * (1.0 + torch.cos(math.pi * ((ratio - 0.38) / 0.08).clamp(0.0, 1.0)))
            keep = torch.where(f <= 0, torch.ones_like(win), win)
        else:
            keep = (((k == 1) & (f < 0.45 * rate)) | (f <= 0)).to(e.dtype)
        parts = [e[:, :h] * keep, e[:, h : h + 1]]
        if nb:
            below = self._band_hi <= (rate / 2 if self.exc == "bandlimit" else -1.0)
            parts.append(e[:, h + 1 : h + 1 + nb] * (below | (f <= 0)).to(e.dtype))
            if self.source.aper:  # breath bands a stage cannot hold are left to the later stages
                fits = self._breath_hi <= (rate / 2 if self.exc == "bandlimit" else -1.0)
                parts.append(e[:, h + 1 + nb :] * fits.repeat(1, 2, 1).to(e.dtype))
        return torch.cat(parts, dim=1)

    def forward(self, content, f0, loud, spk) -> torch.Tensor:
        h, g = self.features(content, f0, loud, spk)
        return self.generate(h, g, self.source(f0[:, : h.shape[-1]]))


def loudness(wav: torch.Tensor) -> torch.Tensor:
    """[B, N] at 48 kHz -> zero-lag dB RMS of each 10 ms frame [B, N // FRAME] with per-frame DC/rumble mean removed."""
    n = wav.shape[1] // FRAME
    frames = wav[:, : n * FRAME].float().reshape(wav.shape[0], n, FRAME)
    ac = frames - frames.mean(dim=-1, keepdim=True)
    return 20.0 * torch.log10(ac.pow(2).mean(-1).sqrt() + 1e-5)


PS_LOOKBACK = 2 * FRAME  # up to 3 * FRAME (30 ms) causal window -> covers 1 full glottal cycle down to 33.3 Hz
_PS_IDX: dict[str, torch.Tensor] = {}


def _ps_idx(device: torch.device) -> torch.Tensor:
    key = str(device)
    buf = _PS_IDX.get(key)
    if buf is None:
        buf = torch.arange(FRAME + PS_LOOKBACK, device=device, dtype=torch.float32)[None, None, :]
        _PS_IDX[key] = buf
    return buf


def pitch_sync_loudness(wav: torch.Tensor, raw_f0: torch.Tensor, prepadded: bool = False) -> torch.Tensor:
    """Causal pitch-synchronous RMS in dB [B, T] over the fewest whole glottal cycles that cover a 10 ms frame:
    one cycle (SR / raw_f0) below 100 Hz, two at 100-200 Hz, three at 200-300 Hz, and so on, so glottal pulses never
    beat against the frame clock (a fixed 10 ms window holds 1.1 cycles at 110 Hz and flickers between one pulse and
    two), with zero multi-frame IIR lag on fast speech. Exact 10 ms (FRAME) when unvoiced. When `prepadded=True`,
    `wav` carries `PS_LOOKBACK` lead samples."""
    max_w = FRAME + PS_LOOKBACK
    if prepadded:
        n = (wav.shape[1] - PS_LOOKBACK) // FRAME
        x = wav[:, : PS_LOOKBACK + n * FRAME].float().unfold(1, max_w, FRAME)
    else:
        n = wav.shape[1] // FRAME
        x = F.pad(wav[:, : n * FRAME].float(), (PS_LOOKBACK, 0)).unfold(1, max_w, FRAME)
    f = raw_f0[:, :n].float()
    cycle = SR / f.clamp_min(33.4)
    whole = torch.ceil(FRAME / cycle - 1e-4) * cycle  # the fewest whole cycles covering FRAME (<= FRAME + one cycle)
    period = torch.where(f > 0, whole, torch.full_like(f, float(FRAME))).clamp(float(FRAME), float(max_w))
    w = (_ps_idx(wav.device) - (float(max_w) - period[..., None]) + 1.0).clamp(0.0, 1.0)
    denom = w.sum(dim=-1, keepdim=True).clamp_min(1.0)
    mean = (x * w).sum(dim=-1, keepdim=True) / denom
    ms = (((x - mean).pow(2) * w).sum(dim=-1, keepdim=True) / denom).clamp_min(0.0)[..., 0]
    return 20.0 * torch.log10(ms.sqrt() + 1e-5)


HIDDEN_GATE = 0.5  # weight of the previous hidden frame on steady voiced frames (smooth_in "g")
HIDDEN_GATE_DB = 3.0  # loudness step (dB) between two frames above which the gate stays shut


def gate_hidden(h: torch.Tensor, f0: torch.Tensor, loud: torch.Tensor, prev: tuple | None = None,
                alpha: float = HIDDEN_GATE) -> torch.Tensor:
    """Gated causal smoothing (smooth_in "g"): h [B, D, T] -> h_t + w (h_{t-1} - h_t), with w = ``alpha`` where frames
    t and t-1 are both voiced (f0 > 0) and their loudness (dB, [B, T]) differs by less than HIDDEN_GATE_DB, else 0.
    It steadies held vowels, where frame-to-frame jitter is heard as roughness (front vowels most), and leaves
    consonants, onsets and voicing edges as they are. h_{t-1} is the unsmoothed frame, so a stream needs only the
    last one: ``prev`` = (h [B, D, 1], f0 [B, 1], loud [B, 1]) before the first frame (None: the first frame is kept).
    ``alpha`` may be a 0-d tensor; at 0 h comes back unchanged."""
    if prev is None:
        hp = torch.cat([h[..., :1], h[..., :-1]], -1)
        fp = torch.cat([torch.zeros_like(f0[:, :1]), f0[:, :-1]], 1)
        lp = torch.cat([loud[:, :1], loud[:, :-1]], 1)
    else:
        hp = torch.cat([prev[0].to(h.dtype), h[..., :-1]], -1)
        fp = torch.cat([prev[1].to(f0.dtype), f0[:, :-1]], 1)
        lp = torch.cat([prev[2].to(loud.dtype), loud[:, :-1]], 1)
    alpha = alpha.to(h.dtype) if torch.is_tensor(alpha) else alpha  # a tensor strength (a recorded graph's) keeps h's type
    w = ((f0 > 0) & (fp > 0) & ((loud.float() - lp.float()).abs() < HIDDEN_GATE_DB)).to(h.dtype) * alpha
    return h + w[:, None] * (hp - h)


TONE_BANDS = ((2000, 8000, 250, 2000), (700, 2000, 250, 700))  # brightness, vowel openness
_TONE_BANKS: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}


def _tone_buffers(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    key = str(device)
    bufs = _TONE_BANKS.get(key)
    if bufs is None:
        win = torch.hann_window(2 * FRAME, device=device)
        f = torch.arange(FRAME + 1, device=device, dtype=torch.float32) * (SR / (2 * FRAME))
        cols = [((f >= lo) & (f < hi)).float() for a, b, c, d in TONE_BANDS for lo, hi in ((a, b), (c, d))]
        bufs = (win, torch.stack(cols, dim=-1))
        _TONE_BANKS[key] = bufs
    return bufs


def tone(wav: torch.Tensor) -> torch.Tensor:
    """[B, N] at 48 kHz -> [B, N // FRAME, 2] in dB: brightness (2-8 kHz against 0.25-2 kHz) and
    openness (0.7-2 kHz against 0.25-0.7 kHz) of each 10 ms frame, from that frame and the one before."""
    n = wav.shape[1] // FRAME
    win, bank = _tone_buffers(wav.device)
    x = F.pad(wav[:, : n * FRAME].float(), (FRAME, 0)).unfold(1, 2 * FRAME, FRAME)  # [B, n, 960]
    S = torch.fft.rfft(x * win).abs().pow(2)
    e = S @ bank + 1e-4  # fixed matmul (no boolean indexing), so CUDA graphs can record it
    return 10.0 * torch.log10(e[..., 0::2] / e[..., 1::2])


ENV_BANDS = 16  # triangular bands, evenly spaced in mel over ENV_RANGE
ENV_RANGE = (150.0, 4500.0)  # Hz: the first three formants
ENV_DIMS = 6  # cepstral coefficients 1-6 of the band levels (0, the level, is left out)
ENV_FRAMES = 300  # relative envelope: the running mean settles into a 3 s average of voiced frames
_ENV_BANKS: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _env_buffers(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = str(device)
    bufs = _ENV_BANKS.get(key)
    if bufs is None:
        import math

        mel = lambda f: 2595.0 * math.log10(1.0 + f / 700.0)
        imel = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
        lo, hi = mel(ENV_RANGE[0]), mel(ENV_RANGE[1])
        edges = torch.tensor([imel(lo + (hi - lo) * i / (ENV_BANDS + 1)) for i in range(ENV_BANDS + 2)])
        f = torch.arange(FRAME + 1, dtype=torch.float32) * (SR / (2 * FRAME))
        cols = []
        for i in range(ENV_BANDS):
            a, b, c = edges[i], edges[i + 1], edges[i + 2]
            cols.append(torch.clamp(torch.minimum((f - a) / (b - a), (c - f) / (c - b)), min=0.0))
        bank = torch.stack(cols, dim=-1)
        k = torch.arange(1, ENV_DIMS + 1, dtype=torch.float32)[None]
        n = torch.arange(ENV_BANDS, dtype=torch.float32)[:, None]
        dct = torch.cos(math.pi * k * (n + 0.5) / ENV_BANDS) * math.sqrt(2.0 / ENV_BANDS)  # orthonormal DCT-II
        bufs = (torch.hann_window(2 * FRAME, device=device), bank.to(device), dct.to(device))
        _ENV_BANKS[key] = bufs
    return bufs


def envelope(wav: torch.Tensor) -> torch.Tensor:
    """[B, N] at 48 kHz -> [B, N // FRAME, ENV_DIMS]: the cepstrum (dB) of each 10 ms frame's levels in ENV_BANDS
    mel bands over ENV_RANGE, coefficients 1..ENV_DIMS: the shape of the formant envelope, not its level. From
    that frame and the one before, like `tone`; CUDA-graph safe."""
    n = wav.shape[1] // FRAME
    win, bank, dct = _env_buffers(wav.device)
    x = F.pad(wav[:, : n * FRAME].float(), (FRAME, 0)).unfold(1, 2 * FRAME, FRAME)
    S = torch.fft.rfft(x * win).abs().pow(2)
    return (10.0 * torch.log10(S @ bank + 1e-6)) @ dct


def relative_env(env: torch.Tensor, f0: torch.Tensor, loud: torch.Tensor,
                 state: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """`envelope` [..., T, D] minus the voice's own running mean over the voiced, active frames before each frame
    -> (relative envelope [..., T, D], state [..., D + 1]: that mean and how many frames it holds).

    A plain average of the first frames that becomes an ENV_FRAMES-frame moving average, so a stream needs no
    warm-up; frames before any voiced frame read 0. What is left is the tract moving away from its usual shape,
    without the speaker's (or microphone's) static colour. No branch on the host: CUDA graphs can record it."""
    d = env.shape[-1]
    st = env.new_zeros(*env.shape[:-2], d + 1) if state is None else state.to(env.dtype).clone()
    out = []
    for i in range(env.shape[-2]):
        ei, mean, cnt = env[..., i, :], st[..., :d], st[..., d:]
        out.append(torch.where(cnt > 0, ei - mean, torch.zeros_like(ei)))
        act = ((f0[..., i] > 0) & (loud[..., i] > -55.0)).to(env.dtype)[..., None]
        rate = act / (cnt + 1.0).clamp_max(float(ENV_FRAMES))
        st = torch.cat([mean + rate * (ei - mean), (cnt + act).clamp_max(float(ENV_FRAMES))], dim=-1)
    return (torch.stack(out, dim=-2) if out else env), st


def settled_env_state(env: torch.Tensor, f0: torch.Tensor, loud: torch.Tensor) -> torch.Tensor:
    """A `relative_env` state as a stream holds it a few seconds into this voice: the mean envelope of the
    voiced, active frames of `env` [B, T, D] (training crops start with it, so they match a running stream)."""
    act = ((f0 > 0) & (loud > -55.0)).to(env.dtype)[..., None]
    n = act.sum(-2)
    mean = (env * act).sum(-2) / n.clamp_min(1.0)
    return torch.cat([mean, torch.where(n > 0, torch.full_like(n, float(ENV_FRAMES)), n)], dim=-1)


class CausalMel(nn.Module):
    """Log-mel at 100 Hz where frame t only uses samples up to the end of frame t."""

    def __init__(self):
        super().__init__()
        import torchaudio

        self.m = torchaudio.transforms.MelSpectrogram(SR, n_fft=1024, hop_length=FRAME, n_mels=128, center=False, power=1.0)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:  # [B, N] -> [B, T, 128]
        return torch.log(self.m(F.pad(wav, (1024 - FRAME, 0))).clamp_min(1e-5)).transpose(1, 2)
