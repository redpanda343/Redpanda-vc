import math
import sys
import types
import unittest

import numpy as np
import torch


def _install_librosa_stub_if_missing():
    try:
        from librosa.filters import mel  # noqa: F401
        return
    except ImportError:
        pass

    def _hz_to_mel(f):
        f = np.asanyarray(f)
        mels = f / (200.0 / 3.0)
        logstep = np.log(6.4) / 27.0
        return np.where(
            f >= 1000.0,
            15.0 + np.log(np.maximum(f, 1e-12) / 1000.0) / logstep,
            mels,
        )

    def _mel_to_hz(m):
        m = np.asanyarray(m)
        logstep = np.log(6.4) / 27.0
        return np.where(
            m >= 15.0,
            1000.0 * np.exp(logstep * (m - 15.0)),
            m * (200.0 / 3.0),
        )

    def mel(sr, n_fft, n_mels=128, fmin=0.0, fmax=None):
        if fmax is None:
            fmax = sr / 2.0
        fftfreqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
        mel_f = _mel_to_hz(
            np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2)
        )
        fdiff = np.diff(mel_f)
        ramps = np.subtract.outer(mel_f, fftfreqs)
        weights = np.zeros((n_mels, len(fftfreqs)), dtype=np.float32)
        for i in range(n_mels):
            weights[i] = np.maximum(
                0.0, np.minimum(-ramps[i] / fdiff[i], ramps[i + 2] / fdiff[i + 1])
            )
        weights *= (2.0 / (mel_f[2 : n_mels + 2] - mel_f[:n_mels]))[:, None]
        return weights

    librosa_mod = types.ModuleType("librosa")
    filters_mod = types.ModuleType("librosa.filters")
    filters_mod.mel = mel
    librosa_mod.filters = filters_mod
    sys.modules["librosa"] = librosa_mod
    sys.modules["librosa.filters"] = filters_mod


_install_librosa_stub_if_missing()

from rvc.train.mel_processing import MultiScaleMelSpectrogramLoss  # noqa: E402


class TestMultiScaleMel22k(unittest.TestCase):
    def test_22k_and_32k_use_tuned_scales_weights_and_tilt(self):
        for sr, seg_len in ((22000, 7920), (32000, 12800)):
            with self.subTest(sample_rate=sr):
                loss_fn = MultiScaleMelSpectrogramLoss(sample_rate=sr)
                self.assertEqual(
                    loss_fn.stft_params,
                    [(10, 64), (20, 128), (40, 256), (80, 512), (160, 1024), (320, 2048)],
                )
                self.assertEqual(loss_fn.scale_weights, [0.5, 1.0, 1.5, 1.5, 1.5, 1.0])
                self.assertAlmostEqual(sum(loss_fn.scale_weights), 7.0, places=6)
                self.assertAlmostEqual(loss_fn.hf_tilt, 1.35, places=6)

                torch.manual_seed(0)
                real = torch.randn(2, 1, seg_len)
                fake = (real + 0.05 * torch.randn_like(real)).requires_grad_(True)
                val = loss_fn(real, fake)
                self.assertTrue(torch.isfinite(val))
                self.assertGreater(val.item(), 0.0)
                val.backward()
                self.assertTrue(torch.isfinite(fake.grad).all())
                self.assertGreater(fake.grad.abs().sum().item(), 0.0)

                # Verify cached bin weights are mean-normalized to 1.0, monotonic in HF,
                # and no mel filterbank row is empty.
                for n_mels, win in loss_fn.stft_params:
                    bw = loss_fn._get_bin_weights(n_mels, real.device).squeeze()
                    self.assertAlmostEqual(bw.mean().item(), 1.0, places=5)
                    self.assertGreater(bw[-1].item(), bw[0].item())
                    mel_bank = loss_fn.mel_banks[(n_mels, win, real.device)]
                    self.assertTrue((mel_bank.max(dim=1).values > 0).all())

    def test_other_srs_preserve_original_defaults(self):
        for sr in (24000, 40000, 48000):
            loss_fn = MultiScaleMelSpectrogramLoss(sample_rate=sr)
            self.assertEqual(
                loss_fn.stft_params,
                [
                    (5, 32),
                    (10, 64),
                    (20, 128),
                    (40, 256),
                    (80, 512),
                    (160, 1024),
                    (320, 2048),
                ],
            )
            self.assertEqual(loss_fn.scale_weights, [1.0] * 7)
            self.assertAlmostEqual(loss_fn.hf_tilt, 1.0, places=6)

            torch.manual_seed(0)
            real = torch.randn(1, 1, 8192)
            fake = real + 0.05 * torch.randn_like(real)
            val = loss_fn(real, fake)
            self.assertTrue(torch.isfinite(val))
            self.assertEqual(len(loss_fn.bin_weights), 0)

    def test_explicit_overrides_respected(self):
        for sr in (22000, 32000):
            loss_fn = MultiScaleMelSpectrogramLoss(
                sample_rate=sr,
                n_mels=[40, 80],
                window_lengths=[256, 512],
                scale_weights=[1.0, 2.0],
                hf_tilt=1.0,
            )
            self.assertEqual(loss_fn.stft_params, [(40, 256), (80, 512)])
            self.assertEqual(loss_fn.scale_weights, [1.0, 2.0])
            self.assertAlmostEqual(loss_fn.hf_tilt, 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
