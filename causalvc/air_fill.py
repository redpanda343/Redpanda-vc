"""Restores the "air" the output low-pass removes, with shaped noise instead of the voice's own top band.

v4 voices mirror harmonics around 12 kHz; the output low-pass (lowpass.py) removes that mirror, but also
the real breath and sibilance above ~10 kHz. Above ~8 kHz voices are noise anyway (no harmonics to
follow), so this fills the removed band with noise:

- Its loudness follows the 6-9 kHz band of the low-passed output, smoothed over 3 ms: it rises on "s"
  and breath and falls silent with the voice. Nothing tonal is copied upward, so no mirror comes back.
- Its spectrum follows the voice's own: a slow, power-weighted average (seconds) of the raw output's
  level per top band against its 6-9 kHz band, starting from a typical voice. Only blocks where the
  6-9 kHz band itself is audible count (in loud vowels with little there, v4's mirror above 12 kHz would
  read as a bright voice), and the result stays within a real voice's range. It fills only what the low-pass takes away
  (1 - |H|^2), so the two add up in power through the crossover.
- No latency: the noise needs no alignment with the voice, so its shaping filter's delay doesn't matter.
"""

import numpy as np
from scipy.signal import butter, firwin2, lfilter, sosfilt, sosfreqz

#: Band edges (Hz) whose level, against the 6-9 kHz band, shapes the noise.
BAND_EDGES = (9000.0, 11000.0, 13000.0, 16000.0, 20000.0, 24000.0)
#: Typical voice: median of 10 EARS speakers (dB per Hz against 6-9 kHz), until the voice's own is known.
DEFAULT_DB = (-2.9, -8.6, -14.9, -19.5, -32.8)
REF_BAND = (6000.0, 9000.0)
ENVELOPE_MS = 3.0
#: The voice's own shape: averaged over this many seconds of speech; the filter follows it twice a second.
SHAPE_SECONDS = 5.0
REDESIGN_SECONDS = 0.5
#: Blocks whose 6-9 kHz band is quieter than this (RMS) don't teach the shape.
QUIET_RMS = 3e-4
#: How far the learned shape may stray from the typical voice (dB): about the spread of real speakers.
SHAPE_RANGE_DB = 8.0
TAPS = 255


class AirFill:
    """Streams blocks: `observe(raw)` learns the voice's top-band shape from the output before the
    low-pass; `process(lowpassed)` returns the noise to add to it."""

    def __init__(self, samplerate, lowpass_sos, seed=None):
        self.samplerate = int(samplerate)
        nyquist = self.samplerate / 2.0
        self.env_sos = butter(4, REF_BAND, btype="band", fs=self.samplerate, output="sos")
        self.env_zi = np.zeros((self.env_sos.shape[0], 2))
        # Band power of unit white noise through the 6-9 kHz filter: turns band power into a per-Hz level.
        self.band_share = (REF_BAND[1] - REF_BAND[0]) / nyquist
        self.decay = float(np.exp(-1.0 / (ENVELOPE_MS * 1e-3 * self.samplerate)))
        self.power = 0.0
        self.rng = np.random.default_rng(seed)
        self.fir_zi = np.zeros(TAPS - 1)
        self.grid = np.linspace(0.0, nyquist, 513)
        _, response = sosfreqz(lowpass_sos, worN=self.grid, fs=self.samplerate)
        self.removed = np.clip(1.0 - np.abs(response) ** 2, 0.0, 1.0)  # power the low-pass takes away
        self.removed[self.grid < BAND_EDGES[0]] = 0.0
        self.bands = [(lo, min(hi, nyquist)) for lo, hi in zip(BAND_EDGES[:-1], BAND_EDGES[1:]) if lo < nyquist]
        self.default_db = np.array(DEFAULT_DB[: len(self.bands)], dtype=np.float64)
        self._cache_n = None
        self.reset_shape()

    def reset_shape(self):
        """Forget the learned shape (a different voice): back to the typical voice."""
        # Power-weighted averages, per Hz: each top band's and the 6-9 kHz band's (set by the first block).
        self.band_power = None
        self.ref_power = None
        self.shape_db = self.default_db.copy()
        self.design()

    def clear(self):
        """Silence the running state (envelope and noise filter), keeping the learned shape."""
        self.env_zi[:] = 0.0
        self.fir_zi[:] = 0.0
        self.power = 0.0

    def design(self):
        centres = np.array([np.sqrt(lo * hi) for lo, hi in self.bands])
        level_db = np.interp(self.grid, centres, self.shape_db)
        gain = np.sqrt(10.0 ** (level_db / 10.0) * self.removed)
        self.fir = firwin2(TAPS, self.grid / self.grid[-1], gain)
        self.since_design = 0

    def observe(self, raw):
        """Learn the voice's own top-band shape from a block of the output before the low-pass."""
        raw = np.asarray(raw, dtype=np.float64)
        n = raw.shape[0]
        if n < 256:
            return
        if self._cache_n != n:
            freqs = np.fft.rfftfreq(n, 1.0 / self.samplerate)
            self._window = np.hanning(n)
            self._window_power = float(np.sum(self._window ** 2))
            self._ref_mask = (freqs >= REF_BAND[0]) & (freqs < REF_BAND[1])
            self._band_masks = [(freqs >= lo) & (freqs < hi) for lo, hi in self.bands]
            self._cache_n = n
        if not self._ref_mask.any() or not all(m.any() for m in self._band_masks):
            return  # too short a block for this rate's bands
        spectrum = np.abs(np.fft.rfft(raw * self._window)) ** 2
        ref = spectrum[self._ref_mask].mean()
        # The 6-9 kHz band's RMS (Parseval, one-sided) must be audible for this block to count.
        ref_rms = np.sqrt(2.0 * spectrum[self._ref_mask].sum() / (n * self._window_power))
        if not ref > 0.0 or ref_rms < QUIET_RMS:
            return
        levels = np.array([spectrum[m].mean() for m in self._band_masks])
        if self.ref_power is None:  # start from the typical voice at this voice's level
            self.ref_power, self.band_power = ref, ref * 10.0 ** (self.default_db / 10.0)
        step = min(1.0, n / (SHAPE_SECONDS * self.samplerate))
        self.ref_power += step * (ref - self.ref_power)
        self.band_power += step * (levels - self.band_power)
        shape = 10.0 * np.log10(np.maximum(self.band_power / self.ref_power, 1e-12))
        self.shape_db = np.clip(shape, self.default_db - SHAPE_RANGE_DB, self.default_db + SHAPE_RANGE_DB)
        self.since_design += n
        if self.since_design >= REDESIGN_SECONDS * self.samplerate:
            self.design()

    def process(self, lowpassed):
        """The noise to add to a block of low-passed output (same length)."""
        lowpassed = np.asarray(lowpassed, dtype=np.float64)
        band, self.env_zi = sosfilt(self.env_sos, lowpassed, zi=self.env_zi)
        power, _ = lfilter([1.0 - self.decay], [1.0, -self.decay], band * band, zi=[self.decay * self.power])
        if power.size:
            self.power = float(power[-1])
        level = np.sqrt(np.maximum(power, 0.0) / self.band_share)
        noise, self.fir_zi = lfilter(self.fir, [1.0], self.rng.standard_normal(lowpassed.shape[0]), zi=self.fir_zi)
        return noise * level
