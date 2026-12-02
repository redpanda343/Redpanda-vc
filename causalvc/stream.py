"""Block-by-block conversion with the causal encoder, pitch tracker and decoder.

Each block, the encoder and pitch tracker run over the last few seconds of
input and only their newly final frames are kept; the decoder then generates
just the new audio from a short history of those frames. Output trails input by
`DELAY` frames (50 ms): the encoder's 40 ms lookahead and the pitch tracker's
52 ms, rounded up to the 10 ms frame clock. Blocks must be multiples of 20 ms.
"""

from __future__ import annotations

import math

import torch
import torchaudio

from causalvc.decoder.model import (
    AP_LOOKBACK,
    BREATH_TAPS,
    FRAME,
    HIDDEN_GATE,
    PS_LOOKBACK,
    SR,
    Decoder,
    aperiodicity,
    gate_hidden,
    loudness,
    pitch_sync_loudness,
    tone,
)
from causalvc.infer import load_encoder
from causalvc.voice import encoder_path
from causalvc.pitch_causal import load_pitch

DELAY = 5  # 100 Hz frames between the newest input and the newest output
#: With the 100 Hz encoder, frames of delay beyond the pitch tracker's lookahead. Its 64 ms window needs 32 ms past a
#: frame's centre and the stream holds (delay + 1) x 10 ms past the newest final frame's centre, so 2 frames leave the
#: last 2 ms of the window to mirror padding (Hann weight under 1%): measured on EARS reading and singing, F0 moves
#: 0.13 cents on average, no voicing decision changes, and the output is as close to the source as with 3 (10 ms more).
PITCH_EDGE_FRAMES = 2
HIST = 128  # frames of features kept for the decoder
GEN = 32  # frames of context the waveform generator is given
F0_RANGE = (32.0, 1400.0)  # Hz: sub-50 Hz vocal fry up to high soprano/whistle
REF_TONE = (-14.5, -6.5)  # dB (brightness, openness) of clean studio modal speech: the target of voices without a tone_ref
TONE_LIFT = (-8.5, 8.5)  # dB: how far the lift darkens a bright microphone or brightens a dark one
TONE_RATE = 0.004  # the tone lift's running average settles over ~250 voiced frames (2.5 s) once warmed up
_REF_TONE_BUF: dict[str, torch.Tensor] = {}

PITCH_CURVE_MODES = ("off", "m2f", "f2m", "custom")
PITCH_CURVE_LUT_SIZE = 256
PITCH_CURVE_RANGE_ST = 18.0
PITCH_CURVE_LP_HZ = 11.0
PITCH_CURVE_UNVOICED = -999.0
DEFAULT_PITCH_CURVE_POINTS = ((-12.0, -12.0), (-6.0, -6.0), (0.0, 0.0), (6.0, 6.0), (12.0, 12.0))


def _pchip_eval(xs: list[float], ys: list[float], query: list[float]) -> list[float]:
    """Fritsch-Carlson monotone cubic Hermite interpolation; constant-slope-1 extrapolation outside [xs[0], xs[-1]]."""
    n = len(xs)
    if n == 0:
        return list(query)
    if n == 1:
        offset = ys[0] - xs[0]
        return [q + offset for q in query]
    h = [xs[i + 1] - xs[i] for i in range(n - 1)]
    d = [(ys[i + 1] - ys[i]) / h[i] for i in range(n - 1)]
    m = [0.0] * n
    if n == 2:
        m[0] = m[1] = d[0]
    else:
        for i in range(1, n - 1):
            if d[i - 1] * d[i] > 0.0:
                w1 = 2.0 * h[i] + h[i - 1]
                w2 = h[i] + 2.0 * h[i - 1]
                m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
            else:
                m[i] = 0.0
        # Endpoints (standard PCHIP three-point shape-preserving formula)
        m0 = ((2.0 * h[0] + h[1]) * d[0] - h[0] * d[1]) / (h[0] + h[1])
        if m0 * d[0] <= 0.0:
            m0 = 0.0
        elif d[0] * d[1] <= 0.0 and abs(m0) > abs(3.0 * d[0]):
            m0 = 3.0 * d[0]
        m[0] = m0

        mn = ((2.0 * h[-1] + h[-2]) * d[-1] - h[-1] * d[-2]) / (h[-1] + h[-2])
        if mn * d[-1] <= 0.0:
            mn = 0.0
        elif d[-1] * d[-2] <= 0.0 and abs(mn) > abs(3.0 * d[-1]):
            mn = 3.0 * d[-1]
        m[-1] = mn

    out = []
    seg = 0
    for q in query:
        if q <= xs[0]:
            out.append(ys[0] + (q - xs[0]))
            continue
        if q >= xs[-1]:
            out.append(ys[-1] + (q - xs[-1]))
            continue
        while seg < n - 2 and q > xs[seg + 1]:
            seg += 1
        t = (q - xs[seg]) / h[seg]
        t2 = t * t
        t3 = t2 * t
        h00 = 2.0 * t3 - 3.0 * t2 + 1.0
        h10 = t3 - 2.0 * t2 + t
        h01 = -2.0 * t3 + 3.0 * t2
        h11 = t3 - t2
        out.append(h00 * ys[seg] + h10 * h[seg] * m[seg] + h01 * ys[seg + 1] + h11 * h[seg] * m[seg + 1])
    return out


def sanitize_pitch_curve_points(points) -> list[list[float]]:
    """Sort, clamp, deduplicate, and enforce monotone y on custom pitch-curve control points."""
    if not points:
        return [[x, y] for x, y in DEFAULT_PITCH_CURVE_POINTS]
    cleaned: list[tuple[float, float]] = []
    for pt in points:
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            continue
        x, y = float(pt[0]), float(pt[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        x = max(-PITCH_CURVE_RANGE_ST, min(PITCH_CURVE_RANGE_ST, x))
        y = max(-24.0, min(24.0, y))
        cleaned.append((x, y))
    if len(cleaned) < 2:
        return [[x, y] for x, y in DEFAULT_PITCH_CURVE_POINTS]
    cleaned.sort(key=lambda item: item[0])
    deduped: list[list[float]] = []
    for x, y in cleaned:
        if deduped and abs(x - deduped[-1][0]) < 0.25:
            deduped[-1][1] = y
        else:
            deduped.append([x, y])
    if len(deduped) < 2:
        return [[x, y] for x, y in DEFAULT_PITCH_CURVE_POINTS]
    # Enforce non-decreasing y so PCHIP stays strictly monotone.
    for i in range(1, len(deduped)):
        if deduped[i][1] < deduped[i - 1][1]:
            deduped[i][1] = deduped[i - 1][1]
    return deduped


def build_pitch_curve_lut(
    mode: str = "off",
    strength: float = 0.35,
    points=None,
) -> list[float]:
    """Bake pitch curve delta Δ(x) = y(x) - x (in semitones) over [-18, +18] st into a 256-entry LUT."""
    n = PITCH_CURVE_LUT_SIZE
    r = PITCH_CURVE_RANGE_ST
    if mode not in PITCH_CURVE_MODES or mode == "off":
        return [0.0] * n
    s = max(0.0, min(1.0, float(strength)))
    xs = [-r + (2.0 * r * i) / (n - 1) for i in range(n)]
    if mode == "m2f":
        if s <= 0.0:
            return [0.0] * n
        s_up = 1.0 + 0.65 * s
        s_dn = 1.0 + 0.30 * s
        r_up, r_dn = 10.0, 7.0
        return [
            ((s_up - 1.0) * r_up * math.tanh(x / r_up)) if x >= 0.0 else ((s_dn - 1.0) * r_dn * math.tanh(x / r_dn))
            for x in xs
        ]
    if mode == "f2m":
        if s <= 0.0:
            return [0.0] * n
        s_up = 1.0 - 0.45 * s
        s_dn = 1.0 - 0.35 * s
        r_up, r_dn = 10.0, 7.0
        return [
            ((s_up - 1.0) * r_up * math.tanh(x / r_up)) if x >= 0.0 else ((s_dn - 1.0) * r_dn * math.tanh(x / r_dn))
            for x in xs
        ]
    # Custom curve via monotone cubic Hermite interpolation; store delta Δ(x) = y(x) - x.
    pts = sanitize_pitch_curve_points(points)
    px = [p[0] for p in pts]
    py = [p[1] for p in pts]
    ys = _pchip_eval(px, py, xs)
    return [y - x for x, y in zip(xs, ys)]


def apply_pitch_curve(
    f0: torch.Tensor,
    lut: torch.Tensor,
    pivot: torch.Tensor,
    enabled: torch.Tensor,
    state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Causal contour-split pitch curve: y = x + Δ(lp(x)) in input semitones around ``pivot`` (Hz).

    Shared across StreamingVC, FastStreamingVC eager, and FastStreamingVC CUDA-graph paths.
    Zero dynamic branching, NaN-safe on unvoiced (f0 == 0) frames, CUDA-graph safe.
    """
    cur = torch.full((1,), PITCH_CURVE_UNVOICED, device=f0.device, dtype=f0.dtype) if state is None else state.clone()
    alpha = 1.0 - math.exp(-2.0 * math.pi * PITCH_CURVE_LP_HZ / 100.0)
    scale = (PITCH_CURVE_LUT_SIZE - 1) / (2.0 * PITCH_CURVE_RANGE_ST)
    max_idx = float(PITCH_CURVE_LUT_SIZE - 1)
    safe_piv = pivot.clamp_min(F0_RANGE[0])
    sentinel = torch.full_like(cur, PITCH_CURVE_UNVOICED)
    out = []
    for i in range(f0.shape[0]):
        fi = f0[i : i + 1]
        voiced = fi > 0
        x = 12.0 * torch.log2(fi.clamp_min(1.0) / safe_piv)
        prev_voiced = cur > -900.0
        x_slow = torch.where(prev_voiced, cur + alpha * (x - cur), x)
        cur = torch.where(voiced, x_slow, sentinel)
        u = ((x_slow + PITCH_CURVE_RANGE_ST) * scale).clamp(0.0, max_idx)
        i0 = u.floor().long()
        i1 = (i0 + 1).clamp_max(PITCH_CURVE_LUT_SIZE - 1)
        frac = u - i0.to(u.dtype)
        delta = lut[i0] + frac * (lut[i1] - lut[i0])
        y = x + delta
        f0_curved = (safe_piv * torch.pow(2.0, y / 12.0)).clamp(*F0_RANGE)
        out.append(torch.where((enabled > 0) & voiced, f0_curved, fi)[0])
    return (torch.stack(out) if out else f0), cur


def update_pitch_meter(meter: torch.Tensor, f0_in: torch.Tensor, f0_out: torch.Tensor) -> None:
    """Record mean voiced input & output Hz for this block in-place (CUDA-graph safe).

    Holds the most recent voiced reading for up to 15 frames (150 ms) across brief
    unvoiced consonants so 10 Hz UI polling never flickers or misses speech.
    """
    v = f0_in > 0
    cnt = v.to(f0_in.dtype).sum()
    has_v = cnt > 0
    zero = meter.new_zeros(())
    in_hz = (f0_in * v).sum() / cnt.clamp_min(1.0)
    out_hz = (f0_out * v).sum() / cnt.clamp_min(1.0)
    age = torch.where(has_v, zero, meter[2] + float(f0_in.shape[0]))
    keep = age <= 15.0
    meter[0] = torch.where(has_v, in_hz, torch.where(keep, meter[0], zero))
    meter[1] = torch.where(has_v, out_hz, torch.where(keep, meter[1], zero))
    meter[2] = age.clamp_max(100.0)


def _ref_tone(device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    key = f"{device}:{dtype}"
    buf = _REF_TONE_BUF.get(key)
    if buf is None:
        buf = torch.tensor(REF_TONE, device=device, dtype=dtype)
        _REF_TONE_BUF[key] = buf
    return buf


def smooth_f0(f0: torch.Tensor, state: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Causal zero-latency micro-jitter smoother on low-pitched F0 [m] (Hz, 0 unvoiced) -> (smoothed [m], state [1]).

    Only damps <25-cent 10 ms glottal-window jitter when 0 < F0 < 145 Hz; real intonation glides (>=32 cents / 10 ms),
    unvoiced-to-voiced onsets, and higher-pitched voices pass through with zero lag. CUDA-graph safe."""
    cur = f0.new_zeros(1) if state is None else state.clone()
    out = []
    for i in range(f0.shape[0]):
        fi = f0[i : i + 1]
        both = (fi > 0) & (cur > 0)
        low_w = ((145.0 - fi) / 35.0).clamp(0.0, 1.0)
        cents = 1200.0 * torch.abs(torch.log2(fi.clamp_min(1.0) / cur.clamp_min(1.0)))
        t = ((cents - 10.0) / 22.0).clamp(0.0, 1.0)
        alpha = 1.0 - low_w * (1.0 - (0.28 + 0.72 * (t * t)))
        blended = cur * (fi.clamp_min(1.0) / cur.clamp_min(1.0)) ** alpha
        cur = torch.where(fi <= 0, torch.zeros_like(fi), torch.where(both, blended, fi))
        out.append(cur[0])
    return (torch.stack(out) if out else f0), cur


def normalize_tone(
    tn: torch.Tensor,
    loud: torch.Tensor,
    raw_f0: torch.Tensor,
    state: torch.Tensor | None = None,
    ref: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shift the input's tone [m, 2] (brightness, openness; dB) by the gap between its long-term average and `ref`
    -> (tone [m, 2], state [3]: that average and how many frames it holds).

    It corrects the microphone (a dark or chest-heavy one is lifted toward what the voice was trained on), not
    the speech: each frame keeps its own movement, so a soft, pure or breathy moment stays as dark as it is
    (ADR 0002). `ref` is the voice's own training audio's average (its checkpoint's ``tone_ref``), else
    REF_TONE. The average is a plain mean of the first frames (a dark mic is corrected within half a second)
    that becomes a ~2.5 s moving average; quiet frames count and are corrected less. CUDA-graph safe."""
    r = _ref_tone(tn.device, tn.dtype) if ref is None else ref.to(tn.dtype)
    st = torch.cat([r, r.new_zeros(1)]) if state is None else state.to(tn.dtype).clone()
    avg, n = st[:2], st[2:]
    out = []
    for i in range(tn.shape[0]):
        ti = tn[i]
        conf = ((loud[i] + 58.0) / 14.0).clamp(0.0, 1.0)
        w = ((raw_f0[i] > 0) & (loud[i] > -55.0)).to(tn.dtype) * conf
        rate = (1.0 / (n + 1.0)).clamp(TONE_RATE, 0.1)
        avg = avg + (rate * w) * (ti - avg)
        n = (n + w).clamp_max(1.0 / TONE_RATE)  # past this the rate stays at TONE_RATE: a long stream's count stays bounded
        lift = (r - avg).clamp(*TONE_LIFT)
        out.append(ti + conf * lift)
    return (torch.stack(out) if out else tn), torch.cat([avg, n])


def tone_reference(audio, device: str = "cuda:0", seconds: float = 1200.0) -> list[float] | None:
    """A voice's average tone (brightness, openness; dB) over up to `seconds` of its training `audio` (a file or
    folder), weighted as normalize_tone weighs frames: the ``tone_ref`` its runtime lifts a microphone toward.
    None when the audio holds no voiced speech."""
    import random

    import soundfile as sf

    from causalvc.index import audio_files
    from causalvc.pitch import Rmvpe

    files = audio_files(audio)
    random.Random(0).shuffle(files)  # a capped measure then spans the whole set
    rmvpe, total, weight, left = Rmvpe(device), torch.zeros(2, dtype=torch.float64), 0.0, int(seconds * SR)
    chunk = 30 * SR
    with torch.no_grad():
        for path in files:
            info = sf.info(str(path))
            step = int(30 * info.samplerate)
            for start in range(0, info.frames, step):
                if left <= 0:
                    break
                wav, sr = sf.read(str(path), dtype="float32", start=start, frames=step, always_2d=True)
                x = torch.from_numpy(wav.mean(1)).to(device)
                if sr != SR:
                    x = torchaudio.functional.resample(x, sr, SR)
                x = x[: min(chunk, left)]
                left -= len(x)
                n = len(x) // FRAME
                if n < 10:
                    continue
                f0 = rmvpe(torchaudio.functional.resample(x, SR, 16000)[None])[0]
                n = min(n, f0.shape[0])
                f0, tn = f0[:n], tone(x[None, : n * FRAME])[0, :n]
                loud = pitch_sync_loudness(x[None, : n * FRAME], f0[None])[0]
                w = ((f0 > 0) & (loud > -55.0)).float() * ((loud + 58.0) / 14.0).clamp(0.0, 1.0)
                total += (tn * w[:, None]).sum(0).double().cpu()
                weight += float(w.sum())
    if weight < 100.0:  # about a second of speech
        return None
    return [round(float(v), 2) for v in total / weight]


def map_f0(
    f0: torch.Tensor,
    ratio: float,
    offset: float = 0.0,
    ceiling: float = 0.0,
    keep: float = 1.0,
    floor: float = 0.0,
    floor_keep: float = 1.0,
) -> torch.Tensor:
    """The pitch the voice is given for the tracked pitch ``f0`` (Hz, 0 unvoiced).

    ``f0 * ratio + offset``, then an optional ``floor`` (Hz, 0 = none) below which only
    ``floor_keep`` (0-1) of the drop is kept in semitones, and an optional ``ceiling`` (Hz,
    0 = none) above which only ``keep`` (0-1) of the rise is kept in semitones. Applies to
    voiced frames only (unvoiced ones stay 0) and stays within ``F0_RANGE``."""
    if offset == 0.0 and ceiling <= 0.0 and floor <= 0.0:
        return f0 * ratio
    y = (f0 * ratio + offset).clamp(*F0_RANGE)
    if floor > 0.0:
        fl = min(floor, ceiling) if ceiling > 0.0 else floor
        y = torch.where(y < fl, fl * (y / fl) ** max(0.0, min(1.0, floor_keep)), y)
    if ceiling > 0.0:
        y = torch.where(y > ceiling, ceiling * (y / ceiling) ** max(0.0, min(1.0, keep)), y)
    return torch.where(f0 > 0, y.clamp(*F0_RANGE), torch.zeros_like(f0))


class StreamingVC:
    def __init__(self, decoder: str, pitch: str, device: str = "cuda:0", encoder: str | None = None, window: float = 4.0,
                 level: float | None = None):
        self.level_target = level  # None (default) leaves the input as is; a dB RMS value turns on a slow automatic gain toward it
        ckpt = torch.load(decoder, map_location="cpu")
        self.device, self.speakers = device, ckpt["speakers"]
        self.enc = load_encoder(encoder_path(encoder or ckpt.get("encoder")), device)
        self.pitch = load_pitch(pitch, device)
        self.dec = Decoder(len(self.speakers), **ckpt["cfg"])
        self.dec.load_state_dict(ckpt["generator"])
        self.dec.to(device).eval()
        self.tone_ref = torch.tensor(ckpt.get("tone_ref") or REF_TONE, dtype=torch.float32, device=device)  # what the tone lift aims for
        # glide="next" slides the excitation pitch to the following frame's value, so it runs one frame behind
        self.hop100 = getattr(self.enc, "hop", 320) == 160
        self.base_delay = (self.pitch.lookahead + PITCH_EDGE_FRAMES) if self.hop100 else DELAY
        self.late = int(self.dec.source.glide == "next")
        self.delay = self.base_delay + self.dec.lookahead + self.late  # frames between the newest input and the newest output
        if self.hop100:
            assert self.enc.lookahead <= self.base_delay
        else:
            assert self.enc.lookahead * 2 <= DELAY - 1 and self.pitch.lookahead + 4 <= DELAY + 1
        self.n = int(window * SR)
        assert self.n >= max(self.base_delay * FRAME + PS_LOOKBACK, self.base_delay * FRAME + AP_LOOKBACK, (self.base_delay + 1) * FRAME) + FRAME
        self.ratio, self.offset, self.ceiling, self.keep, self.floor, self.floor_keep, self.spk = 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, None
        self.pitch_lut = torch.zeros(PITCH_CURVE_LUT_SIZE, device=device)
        self.curve_pivot = torch.tensor(120.0, device=device)
        self.curve_enabled = torch.zeros((), device=device)
        self.meter_f0 = torch.zeros(3, device=device)
        self.index, self.rate = None, 0.0  # the voice's index (causalvc.index) and its strength
        self.hidden_gate = HIDDEN_GATE if "g" in self.dec.smooth_in else 0.0  # gated hidden-frame smoothing (decoder.model.gate_hidden)
        self.reset()

    def set_pitch_curve(
        self,
        mode: str = "off",
        strength: float = 0.35,
        pivot_hz: float = 120.0,
        points=None,
    ) -> None:
        """Update the contour-split pitch curve LUT and baseline pivot in place."""
        lut = build_pitch_curve_lut(mode, strength, points)
        self.pitch_lut.copy_(torch.tensor(lut, device=self.device, dtype=self.pitch_lut.dtype))
        self.curve_pivot.fill_(max(F0_RANGE[0], min(F0_RANGE[1], float(pivot_hz))))
        active = 1.0 if (mode in ("m2f", "f2m") and float(strength) > 0.0) or mode == "custom" else 0.0
        self.curve_enabled.fill_(active)

    def latest_pitch_hz(self) -> tuple[float, float]:
        """Most recent block's mean voiced (input_hz, output_hz); held up to 150 ms after the last voiced frame."""
        vals = self.meter_f0.detach().cpu().tolist()
        return float(vals[0]), float(vals[1])

    def set_index(self, frames: torch.Tensor | None) -> None:
        """The voice's index frames [N, C] (None: no index)."""
        self.index = None if frames is None else frames.to(self.device, torch.float32)
        self.index_unit = None if frames is None else torch.nn.functional.normalize(self.index, dim=-1)

    def set_index_rate(self, rate: float) -> None:
        """How much of each content frame comes from the index (0 = none, 1 = all)."""
        self.rate = max(0.0, min(1.0, float(rate)))

    def set_hidden_gate(self, on: bool) -> None:
        """Switch gated hidden-frame smoothing (steadier held vowels) on or off; the stream carries on."""
        self.hidden_gate = HIDDEN_GATE if on else 0.0

    def set_voice(
        self,
        speaker: str,
        semitones: float = 0.0,
        offset_hz: float = 0.0,
        ceiling_hz: float = 0.0,
        ceiling_keep: float = 1.0,
        floor_hz: float = 0.0,
        floor_keep: float = 1.0,
    ) -> None:
        """The voice to convert to and its pitch mapping; see ``map_f0``."""
        self.spk = torch.tensor([self.speakers.index(speaker)], device=self.device)
        self.ratio, self.offset = 2.0 ** (semitones / 12.0), float(offset_hz)
        self.ceiling, self.keep = float(ceiling_hz), float(ceiling_keep)
        self.floor, self.floor_keep = float(floor_hz), float(floor_keep)

    def reset(self) -> None:
        d = self.device
        self.buf = torch.zeros(self.n, device=d)
        self.content = torch.zeros(HIST, 768, device=d)
        self.f0 = torch.zeros(HIST, device=d)
        self.voicing = torch.zeros(HIST, device=d)
        self.loud = torch.full((HIST,), -100.0, device=d)
        self.tone = torch.zeros(HIST, 2, device=d)
        self.exc = torch.zeros(self.dec.source.channels, HIST * FRAME, device=d)
        self.phase = torch.zeros(1, dtype=torch.float64, device=d)
        self.prev_f0 = torch.zeros(1, device=d)
        self.smooth_state = torch.zeros(1, device=d)
        self.curve_state = torch.full((1,), PITCH_CURVE_UNVOICED, device=d)
        self.tone_state = torch.cat([self.tone_ref, self.tone_ref.new_zeros(1)])
        self.meter_f0.zero_()
        self.pending_f0 = torch.zeros(1, device=d)  # newest pitch frame, whose excitation waits for the next one
        self.pending_v = torch.zeros(1, device=d)
        if self.dec.source.aper:
            self.prev_ap = torch.ones(1, self.dec.source.aper, device=d)
            self.pending_ap = torch.ones(1, self.dec.source.aper, device=d)
            self.breath_white = torch.zeros(1, self.dec.source.aper, BREATH_TAPS - 1, device=d)
        else:
            self.prev_ap = self.pending_ap = self.breath_white = None
        self.level, self.level_pow, self.level_n, self.gain = -23.0, 0.0, 0, 1.0  # running speech level (dB, power), frames seen, gain

    LEVEL_BAND = 5.0  # dB above the target that still counts as an ordinary level and is left alone

    def normalise(self, block: torch.Tensor, m: int) -> torch.Tensor:
        """Slow automatic gain for microphones far from ordinary speech levels. The decoder
        is conditioned on loudness and was trained on speech at ordinary levels, so a very
        quiet microphone would otherwise be rendered as soft, dull speech.

        The speech level is the mean power of frames within 20 dB of the running level, so
        pauses and word tails do not drag it down. Nothing changes until 0.3 s of speech has
        been heard, input already between the target and LEVEL_BAND above it is left untouched,
        and the gain moves at most 10 dB per second."""
        db = loudness(block[None])[0]
        floor = max(self.level - 20.0, -60.0) if self.level_n else -50.0
        for v in db[db > floor].tolist():
            self.level_n += 1
            p = self.level_pow + (10 ** (v / 10) - self.level_pow) * max(1.0 / self.level_n, 1.0 / 300.0)
            self.level_pow, self.level = p, 10 * math.log10(p)
        want = 0.0
        if self.level_n >= 30:
            lo, hi = self.level_target, self.level_target + self.LEVEL_BAND
            want = min(max(lo - self.level, 0.0), 30.0) if self.level < lo else max(hi - self.level, -12.0) if self.level > hi else 0.0
        step = 0.1 * m  # dB this block may move
        now = 20 * math.log10(self.gain)
        gain = 10 ** ((now + min(max(want - now, -step), step)) / 20)
        ramp = torch.linspace(self.gain, gain, block.shape[0] + 1, device=block.device)[1:]
        self.gain = gain
        return (block * ramp).clamp(-1.0, 1.0)

    @torch.no_grad()
    def process(self, block: torch.Tensor) -> torch.Tensor:
        """[n] at 48 kHz (n a multiple of 960 at 50 Hz, or 480 at 100 Hz) -> [n], delayed by base_delay frames."""
        m = block.shape[0] // FRAME  # new 100 Hz frames
        assert block.shape[0] == m * FRAME and m >= 1 and (self.hop100 or m % 2 == 0)
        D = self.base_delay
        block = block.to(self.device)
        if self.level_target is not None:
            block = self.normalise(block, m)
        self.buf = torch.cat([self.buf[block.shape[0] :], block])
        total = self.n // FRAME
        frames = torch.arange(total - D - m, total - D, device=self.device)  # frames made final now

        wav16 = torchaudio.functional.resample(self.buf[None], SR, 16000)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.buf.is_cuda):
            steps = self.enc.forward(wav16).float()[0]  # step t is content frame t - lookahead
        if self.hop100:
            content = steps[frames + self.enc.lookahead]
            if self.index is not None and self.rate > 0:
                from causalvc.index import lookup

                content = torch.lerp(content, lookup(content, self.index, self.index_unit), self.rate)
        else:
            idx_curr = frames // 2 + self.enc.lookahead
            if "c" in self.dec.smooth_in:
                idx_prev = (frames // 2 - 1).clamp_min(0) + self.enc.lookahead
                c_curr, c_prev = steps[idx_curr], steps[idx_prev]
                if self.index is not None and self.rate > 0:
                    from causalvc.index import lookup

                    c_curr = torch.lerp(c_curr, lookup(c_curr, self.index, self.index_unit), self.rate)
                    c_prev = torch.lerp(c_prev, lookup(c_prev, self.index, self.index_unit), self.rate)
                even = (frames % 2 == 0)[:, None]
                content = torch.where(even, 0.5 * (c_curr + c_prev), c_curr)
            else:
                content = steps[idx_curr]
                if self.index is not None and self.rate > 0:
                    from causalvc.index import lookup

                    content = torch.lerp(content, lookup(content, self.index, self.index_unit), self.rate)
        sal = torch.sigmoid(self.pitch.forward(wav16).float())  # step t is pitch frame t - lookahead
        raw_f0_all, raw_v = self.pitch.decode_with_voicing(sal)
        raw_f0 = raw_f0_all[0, frames + self.pitch.lookahead]
        v = raw_v[0, frames + self.pitch.lookahead]
        f0_s, self.smooth_state = smooth_f0(raw_f0, self.smooth_state)
        f0_c, self.curve_state = apply_pitch_curve(
            f0_s, self.pitch_lut, self.curve_pivot, self.curve_enabled, self.curve_state
        )
        f0 = map_f0(f0_c, self.ratio, self.offset, self.ceiling, self.keep, self.floor, self.floor_keep)
        update_pitch_meter(self.meter_f0, f0_s, f0)
        start_s = int(frames[0].item()) * FRAME - PS_LOOKBACK
        assert start_s >= 0, "StreamingVC window is too short for pitch_sync_loudness lookback"
        end_s = int(frames[-1].item() + 1) * FRAME
        loud = pitch_sync_loudness(self.buf[None, start_s:end_s], raw_f0[None], prepadded=True)[0]

        use_v = self.dec.expressive
        use_ap = bool(self.dec.source.aper)
        ap = None
        if use_ap:
            start_ap = int(frames[0].item()) * FRAME - AP_LOOKBACK
            assert start_ap >= 0, "StreamingVC window is too short for aperiodicity lookback"
            ap = aperiodicity(
                self.buf[None, start_ap:end_s],
                raw_f0[None],
                causal=True,
                edges=self.dec.source.breath_edges,
                prepadded=True,
            )[0]
        if self.late:  # excitation for the frame before each new one, now that its following pitch is known
            f0_e = torch.cat([self.pending_f0, f0[:-1]])
            v_e = torch.cat([self.pending_v, v[:-1]]) if use_v else None
            ap_e = torch.cat([self.pending_ap, ap[:-1]], dim=0) if use_ap else None
            exc = self.dec.source(
                f0_e[None],
                self.phase,
                nxt=f0[-1:],
                voicing=None if v_e is None else v_e[None],
                nxt_v=v[-1:] if use_v else None,
                ap=None if ap_e is None else ap_e[None],
                nxt_ap=ap[-1:] if use_ap else None,
                breath_state=self.breath_white if use_ap else None,
            )[0]
            self.pending_f0, self.pending_v = f0[-1:], v[-1:]
            if use_ap:
                self.pending_ap = ap[-1:]
        else:
            exc = self.dec.source(
                f0[None],
                self.phase,
                self.prev_f0,
                voicing=v[None] if use_v else None,
                ap=None if ap is None else ap[None],
                prev_ap=self.prev_ap if use_ap else None,
                breath_state=self.breath_white if use_ap else None,
            )[0]
        self.phase, self.prev_f0 = self.dec.source.last_phase, f0[-1:]
        if use_ap:
            self.prev_ap = ap[-1:]
            self.breath_white = self.dec.source.last_breath_white
        self.content = torch.cat([self.content[m:], content])
        self.f0 = torch.cat([self.f0[m:], f0])
        self.voicing = torch.cat([self.voicing[m:], v])
        self.loud = torch.cat([self.loud[m:], loud])
        if self.dec.tone is not None:
            tn_new, self.tone_state = normalize_tone(tone(self.buf[None])[0, frames], loud, raw_f0, self.tone_state, self.tone_ref)
            self.tone = torch.cat([self.tone[m:], tn_new])
        self.exc = torch.cat([self.exc[:, m * FRAME :], exc], dim=1)

        dec = self.dec
        g = dec.speaker(self.spk)
        x = dec.content(self.content[None]) + dec.pitch_embed(self.f0[None])
        x = x + dec.loud((self.loud[None, :, None] + 40.0) / 20.0)
        if dec.f0_proj is not None:
            x = x + dec.f0_proj(dec.register_vec(self.f0[None], self.voicing[None]).to(dec.f0_proj.weight.dtype))
        if dec.tone is not None:
            tn = dec.tone((self.tone[None] / 10.0).to(dec.tone.weight.dtype))
            if dec.expressive:
                tn = tn * dec.tone_gate(self.loud[None])[..., None].to(tn.dtype)
            x = x + tn
        x = x.transpose(1, 2)
        for b in dec.blocks:
            x = b(x, g)
        if "h" in dec.smooth_in:  # as Decoder.features does
            x = (x + torch.nn.functional.pad(x, (1, 0), mode="replicate")[..., :-1]) / 2
        if self.hidden_gate:
            x = gate_hidden(x, self.f0[None, : x.shape[-1]], self.loud[None, : x.shape[-1]], alpha=self.hidden_gate)
        k, a = m + GEN, dec.lookahead + self.late  # the last `a` frames still lack their future input or excitation
        end = x.shape[-1] - a
        e = self.late  # the excitation buffer runs this many frames behind the features
        reg = dec.register_vec(self.f0[None, end - k : end], self.voicing[None, end - k : end]) if dec.reg_cond is not None else None
        y = dec.generate(x[..., end - k : end], g, self.exc[None, :, (end - k + e) * FRAME : (end + e) * FRAME], reg=reg)
        return y[0, 0, -m * FRAME :]
