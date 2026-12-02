from threading import Lock

import numpy as np
import torch

from causalvc.limiter import PeakLimiter
from causalvc.lowpass import OutputLowPass
from causalvc.noise_gate import NoiseGate
from causalvc.realtime_backend import CausalVC, SAMPLE_RATE
from causalvc.treble_softener import DELAY_SECONDS, TrebleSoftener
from shared.tools.causal_voices import PITCH_MAP_DEFAULTS, VOICE_DEFAULTS, voice_settings


class CausalRealtime:
    def __init__(self, settings, device):
        if not VOICE_DEFAULTS.keys() <= settings.keys():
            for key, value in voice_settings(settings["model_path"]).items():
                settings.setdefault(key, value)
        self.settings = settings
        self.device = device
        self.lock = Lock()
        self.voice = CausalVC(
            settings["pitch"],
            settings["model_path"],
            device,
            *(settings[key] for key in PITCH_MAP_DEFAULTS),
            cuda_graphs=True,
            index_rate=settings["index_rate"],
            vowel_smoothing=settings.get("vowel_smoothing"),
        )
        self.gate = NoiseGate(SAMPLE_RATE)
        self.softener = TrebleSoftener()
        lpf_enabled = settings.get("output_lpf")
        if lpf_enabled is None:
            lpf_enabled = not self.voice.is_antialiased
        self.lowpass = OutputLowPass(SAMPLE_RATE, enabled=bool(lpf_enabled))
        self.limiter = PeakLimiter(SAMPLE_RATE)

    @property
    def delay_seconds(self):
        return self.voice.delay_seconds + DELAY_SECONDS

    def reset(self):
        with self.lock:
            self.gate.reset()
            self.softener = TrebleSoftener()
            self.lowpass.reset()
            self.limiter.reset()
            self.voice.reset_stream_state()

    def prepare(self, sample_rate):
        if sample_rate != SAMPLE_RATE:
            raise ValueError("Causal Voice Changer requires a 48 kHz audio route.")
        multiple = self.voice.block_multiple
        frames = max(1, round(self.settings["block_time"] * SAMPLE_RATE / multiple)) * multiple
        self.gate.reset()
        self.softener = TrebleSoftener()
        self.lowpass.reset()
        self.limiter.reset()
        self.voice.warm(frames)
        return frames

    def process(self, samples):
        with self.lock:
            block = self.gate.process(samples, self.settings["threshold"])
            output = self.voice.process(torch.from_numpy(block).to(self.device)).cpu().numpy()
            output = self.softener.process(output)
            return self.lowpass.process(output)

    def change_pitch(self, pitch):
        with self.lock:
            self.voice.change_key(pitch)

    def change_index_rate(self, rate):
        with self.lock:
            self.voice.change_index_rate(rate)

    def change_pitch_map(self):
        with self.lock:
            self.voice.change_pitch_map(*(self.settings[key] for key in PITCH_MAP_DEFAULTS))

    def output_gain(self, samples, gain):
        with self.lock:
            return self.limiter.process(samples * np.float32(gain))
