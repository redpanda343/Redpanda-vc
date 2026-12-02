"""Output low-pass filter for taming v4 high-end aliasing/mirroring.

Uses a causal 8th-order Chebyshev-II SOS filter (monotonic passband, -3 dB around
10 kHz, -30 dB at 12 kHz, -60 dB stopband at 13 kHz) at 48 kHz.  Toggling on or off
crossfades cleanly across one audio block so live switching never clicks.

The band it removes is refilled with shaped noise (air_fill.py): breath and sibilance come back without
the mirror. `air=False` gives the bare filter (tests).
"""

import numpy as np
from scipy.signal import cheby2, sosfilt

from causalvc.air_fill import AirFill

SAMPLE_RATE = 48000
FILTER_ORDER = 8
STOPBAND_HZ = 13000.0
STOPBAND_DB = 60.0


class OutputLowPass:
    """Streams mono float32 blocks with a toggleable 13 kHz stopband Chebyshev-II LPF."""

    def __init__(self, samplerate=SAMPLE_RATE, stopband_hz=STOPBAND_HZ, enabled=False, air=True):
        self.samplerate = int(samplerate)
        self.stopband_hz = float(stopband_hz)
        nyquist = self.samplerate * 0.5
        stop = min(max(self.stopband_hz, 4000.0), nyquist - 500.0)
        self.sos = cheby2(FILTER_ORDER, STOPBAND_DB, stop, btype="low", fs=self.samplerate, output="sos")
        self.zi = np.zeros((self.sos.shape[0], 2), dtype=np.float64)
        self._enabled = bool(enabled)
        self._pending_fade = None  # "in" | "out" | None
        self.air = AirFill(self.samplerate, self.sos) if air else None

    @property
    def enabled(self):
        return self._enabled

    def reset_air_shape(self):
        """A different voice: forget the learned shape of its top band."""
        if self.air is not None:
            self.air.reset_shape()

    def reset(self):
        self.zi = np.zeros((self.sos.shape[0], 2), dtype=np.float64)
        self._pending_fade = None
        if self.air is not None:
            self.air.clear()
            self.air.reset_shape()

    def set_enabled(self, enabled):
        wanted = bool(enabled)
        if wanted == self._enabled:
            return
        self._enabled = wanted
        if wanted:
            self.zi = np.zeros((self.sos.shape[0], 2), dtype=np.float64)
            self._pending_fade = None if self._pending_fade == "out" else "in"
        else:
            if self._pending_fade == "in":
                self._pending_fade = None
            else:
                self._pending_fade = "out"

    def process(self, block):
        arr = np.asarray(block, dtype=np.float32)
        n = arr.shape[0]
        if n == 0:
            return arr
        fade = self._pending_fade
        if not self._enabled and fade is None:
            return arr
        raw = arr.astype(np.float64)
        filtered, self.zi = sosfilt(self.sos, raw, zi=self.zi)
        if self.air is not None:
            self.air.observe(raw)
            filtered = filtered + self.air.process(filtered)
        wet = filtered.astype(np.float32)
        if fade is None:
            return wet
        w = np.linspace(0.0, 1.0, n, endpoint=False, dtype=np.float32)
        self._pending_fade = None
        if fade == "in":
            return arr * (1.0 - w) + wet * w
        # fade == "out": crossfade wet -> dry, then clear state
        self.zi = np.zeros((self.sos.shape[0], 2), dtype=np.float64)
        if self.air is not None:
            self.air.clear()
        return wet * (1.0 - w) + arr * w
