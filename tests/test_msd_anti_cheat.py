import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from rvc.algorithm.discriminators import (
    DiscriminatorP,
    DiscriminatorS,
    MultiPeriodDiscriminator,
)
from rvc.algorithm.synthesizers import Synthesizer
from rvc.train.train import (
    DISC_JITTER_SHIFT,
    MSD0_R1_INTERVAL,
    Trainer,
    jitter_discriminator_pair,
    msd0_r1_penalty,
    nyquist_mirror_energy,
    nyquist_mirror_loss,
    parse_arguments,
    upsample_anti_imaging_loss,
)
from rvc.train.utils import HParams


class MSDAntiCheatTests(unittest.TestCase):
    def test_discriminator_s_dc_invariance(self):
        torch.manual_seed(0)
        x = torch.randn(2, 1, 2048) * 0.2
        for full_msd in (False, True):
            with self.subTest(full_msd=full_msd):
                branch = DiscriminatorS(full_msd=full_msd).eval()
                base_score, base_fmaps = branch(x)
                dc = torch.tensor([[[0.07]], [[-0.09]]])
                shifted_score, shifted_fmaps = branch(x + dc)
                torch.testing.assert_close(shifted_score, base_score, atol=1e-5, rtol=1e-5)
                for a, b in zip(shifted_fmaps, base_fmaps, strict=True):
                    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)

    def test_discriminator_p_dc_invariance(self):
        torch.manual_seed(0)
        x = torch.randn(2, 1, 2048) * 0.2
        dc = torch.tensor([[[0.07]], [[-0.09]]])
        for period in (2, 11):
            with self.subTest(period=period):
                branch = DiscriminatorP(period).eval()
                base_score, base_fmaps = branch(x)
                shifted_score, shifted_fmaps = branch(x + dc)
                torch.testing.assert_close(shifted_score, base_score, atol=1e-5, rtol=1e-5)
                for a, b in zip(shifted_fmaps, base_fmaps, strict=True):
                    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)

    def test_jitter_discriminator_pair_alignment_shape_and_rng_isolation(self):
        torch.manual_seed(42)
        global_before = torch.get_rng_state()
        gen = torch.Generator(device="cpu").manual_seed(123)
        wave = torch.arange(2 * 1 * 512, dtype=torch.float32).view(2, 1, 512)
        y_hat = wave.clone().requires_grad_(True)

        offsets = set()
        for _ in range(32):
            w_d, y_d = jitter_discriminator_pair(wave, y_hat, max_shift=DISC_JITTER_SHIFT, generator=gen)
            self.assertEqual(w_d.shape, (2, 1, 512 - DISC_JITTER_SHIFT))
            self.assertEqual(y_d.shape, w_d.shape)
            self.assertTrue(w_d.is_contiguous())
            self.assertTrue(y_d.is_contiguous())
            torch.testing.assert_close(w_d, y_d)
            offsets.add(int(w_d[0, 0, 0].item()))

        self.assertGreater(len(offsets), 10)
        self.assertTrue(all(0 <= off < DISC_JITTER_SHIFT for off in offsets))
        torch.testing.assert_close(torch.get_rng_state(), global_before)

        # Verify gradients flow back to y_hat through the cropped slice.
        y_d.sum().backward()
        self.assertIsNotNone(y_hat.grad)
        self.assertEqual(int(y_hat.grad.sum().item()), 2 * (512 - DISC_JITTER_SHIFT))

        # Short signals bypass jitter cleanly.
        short = torch.randn(1, 1, 128)
        w_s, y_s = jitter_discriminator_pair(short, short, max_shift=DISC_JITTER_SHIFT, generator=gen)
        self.assertIs(w_s, short)
        self.assertIs(y_s, short)

    def test_msd0_r1_penalty_double_backward_and_scale_invariance(self):
        torch.manual_seed(7)
        for full_msd in (False, True):
            with self.subTest(full_msd=full_msd):
                disc = MultiPeriodDiscriminator(version="v3", full_msd=full_msd)
                # Slightly boost weight_g on all MSD branches so initial R1 is cleanly non-zero.
                scale_count = disc.num_scales
                with torch.no_grad():
                    for sub in disc.discriminators[:scale_count]:
                        for p in sub.parameters():
                            if p.ndim >= 2:
                                p.mul_(2.0)

                x_short = torch.randn(1, 1, 4096) * 0.2
                r1_short = msd0_r1_penalty(disc, x_short)
                self.assertIsNotNone(r1_short)
                self.assertTrue(torch.isfinite(r1_short))
                self.assertGreater(r1_short.item(), 0.0)

                disc.zero_grad(set_to_none=True)
                r1_short.backward()
                for sub in disc.discriminators[:scale_count]:
                    s_grads = [p.grad for p in sub.parameters() if p.grad is not None]
                    self.assertGreater(len(s_grads), 0)
                    self.assertTrue(all(torch.isfinite(g).all() for g in s_grads))
                    self.assertGreater(sum(g.abs().sum().item() for g in s_grads), 0.0)
                for other in disc.discriminators[scale_count:]:
                    for p in other.parameters():
                        self.assertIsNone(p.grad)

                # Repeating the same clip across batch should preserve exact mean R1.
                x_batch = x_short.repeat(2, 1, 1)
                r1_batch = msd0_r1_penalty(disc, x_batch)
                torch.testing.assert_close(r1_batch, r1_short, atol=1e-5, rtol=1e-4)

    def test_upsample_anti_imaging_loss_behaviour(self):
        cfg = json.loads(Path("rvc/configs/40000.json").read_text())
        cfg["model"]["hidden_channels"] = cfg["model"]["inter_channels"] = 8
        cfg["model"]["filter_channels"] = 16
        cfg["model"]["upsample_initial_channel"] = 32
        cfg["model"]["n_layers"] = 1

        torch.manual_seed(0)
        gen = Synthesizer(1025, 32, **cfg["model"], use_f0=True, sr=40000, vocoder="HiFi-GAN")
        eo0 = upsample_anti_imaging_loss(gen)
        self.assertIsNotNone(eo0)
        self.assertTrue(torch.isfinite(eo0))
        self.assertGreater(eo0.item(), 0.2)

        up_params = [p for up in gen.dec.ups for p in up.parameters()]
        self.assertGreater(len(up_params), len(list(gen.dec.ups[-1].parameters())))
        opt = torch.optim.Adam(up_params, lr=5e-2)
        for _ in range(30):
            opt.zero_grad(set_to_none=True)
            loss = upsample_anti_imaging_loss(gen)
            loss.backward()
            opt.step()
        eo_after = upsample_anti_imaging_loss(gen).item()
        self.assertLess(eo_after, eo0.item() * 0.2)

        # Exact equivalence to (p0 - p1)^2 for stride-2, and non-zero coverage for stride-5/11.
        conv2 = torch.nn.ConvTranspose1d(4, 4, 4, stride=2)
        w2 = conv2.weight.float()
        expected_s2 = (w2[..., 0::2].sum(-1) - w2[..., 1::2].sum(-1)).pow(2).sum() / (
            w2.pow(2).sum() + 1e-12
        )
        got_s2 = upsample_anti_imaging_loss(SimpleNamespace(dec=SimpleNamespace(ups=[conv2])))
        torch.testing.assert_close(got_s2, expected_s2, atol=1e-6, rtol=1e-5)

        fake_s5 = SimpleNamespace(
            dec=SimpleNamespace(ups=[torch.nn.ConvTranspose1d(4, 4, 10, stride=5)])
        )
        s5_loss = upsample_anti_imaging_loss(fake_s5)
        self.assertIsNotNone(s5_loss)
        self.assertGreater(s5_loss.item(), 0.0)

        # Non-divisible kernel / stride-1 / RefineGAN decoders return None safely.
        gen_ref = Synthesizer(1025, 32, **cfg["model"], use_f0=True, sr=40000, vocoder="RefineGAN")
        self.assertIsNone(upsample_anti_imaging_loss(gen_ref))
        fake_nondiv = SimpleNamespace(
            dec=SimpleNamespace(ups=[torch.nn.ConvTranspose1d(4, 4, 7, stride=4)])
        )
        self.assertIsNone(upsample_anti_imaging_loss(fake_nondiv))
        fake_stride1 = SimpleNamespace(
            dec=SimpleNamespace(ups=[torch.nn.ConvTranspose1d(4, 4, 4, stride=1)])
        )
        self.assertIsNone(upsample_anti_imaging_loss(fake_stride1))

    def test_nyquist_mirror_loss_selectivity_and_edge_cases(self):
        torch.manual_seed(0)
        sr = 22000
        batch = 4
        t = torch.arange(sr, dtype=torch.float32) / sr
        sign = ((-1.0) ** torch.arange(sr, dtype=torch.float32)).view(1, 1, -1)

        # Build clean multi-clip voice-like low-frequency signals with varying pitches/phases.
        clips = []
        for b in range(batch):
            f0 = 220.0 + 95.0 * b
            phase = 0.7 * b
            sig = (
                0.5 * torch.sin(2.0 * torch.pi * f0 * t + phase)
                + 0.3 * torch.sin(2.0 * torch.pi * 2.0 * f0 * t + 2.0 * phase)
                + 0.15 * torch.sin(2.0 * torch.pi * 3.0 * f0 * t + 3.0 * phase)
            )
            clips.append(sig)
        real_lo = torch.stack(clips).unsqueeze(1)  # [B, 1, sr]
        # Add realistic un-mirrored random-phase high-frequency air/sibilance.
        real_hf = torch.randn_like(real_lo) * 0.05
        real_hf = real_hf - torch.nn.functional.avg_pool1d(
            real_hf, kernel_size=5, stride=1, padding=2
        )
        wave = real_lo + real_hf

        # Exact match has zero excess loss.
        self.assertEqual(nyquist_mirror_loss(wave, wave).item(), 0.0)

        # Inject a 5% (-26 dB) (-1)^n mirrored component vs equal-RMS random HF air/sibilance.
        mirror_comp = 0.05 * (real_lo * sign)
        extra_hf = torch.randn_like(real_lo)
        extra_hf = extra_hf - torch.nn.functional.avg_pool1d(
            extra_hf, kernel_size=5, stride=1, padding=2
        )
        extra_hf = extra_hf * (mirror_comp.pow(2).mean().sqrt() / extra_hf.pow(2).mean().sqrt())

        y_mirrored = (wave + mirror_comp).detach().requires_grad_(True)
        y_air = (wave + extra_hf).detach().requires_grad_(True)
        loss_mir = nyquist_mirror_loss(y_mirrored, wave)
        loss_air = nyquist_mirror_loss(y_air, wave)

        # Mirror loss must strongly penalize (-1)^n mirroring while barely reacting to random HF air.
        self.assertGreater(loss_mir.item(), 5e-2)
        self.assertGreater(loss_mir.item(), loss_air.item() * 20.0)

        # Penultimate stride-2 (Fs/4) cosine-modulated sidebands (Fs/4 - f and Fs/4 + f) must also
        # be caught cleanly without touching 0..Fs/8 fundamental voice frequencies.
        carrier_q = torch.cos(0.5 * torch.pi * torch.arange(sr, dtype=torch.float32)).view(1, 1, -1)
        u2_mirror = 0.05 * (real_lo * carrier_q)
        y_u2 = (wave + u2_mirror).detach().requires_grad_(True)
        loss_u2 = nyquist_mirror_loss(y_u2, wave)
        self.assertGreater(loss_u2.item(), 5e-2)
        self.assertGreater(loss_u2.item(), loss_air.item() * 20.0)
        loss_u2.backward()
        self.assertTrue(torch.isfinite(y_u2.grad).all())
        self.assertGreater((y_u2.grad * u2_mirror).sum().item(), 0.0)
        u2_grad_spec = torch.fft.rfft(y_u2.grad.squeeze(1), dim=-1)
        n_q = u2_grad_spec.size(-1) // 4
        lo_u2_grad = u2_grad_spec[:, : n_q - 16].abs().pow(2).sum().item()
        sb_u2_grad = u2_grad_spec[:, n_q + 16 : 3 * n_q].abs().pow(2).sum().item()
        self.assertGreater(sb_u2_grad, lo_u2_grad * 20.0)

        # Embedding a single mirrored clip inside a multi-pitch batch must not dilute its
        # per-clip coherence across unrelated clips (only the standard 1/B mean scaling applies).
        solo_y = (wave[:1] + mirror_comp[:1]).detach().requires_grad_(True)
        nyquist_mirror_loss(solo_y, wave[:1]).backward()
        solo_grad_rms = solo_y.grad[0].pow(2).mean().sqrt().item()

        mixed_real = torch.cat([wave[:1], wave[1:].repeat(5, 1, 1)], dim=0)  # B=16
        mixed_fake = mixed_real.clone()
        mixed_fake[:1] = wave[:1] + mirror_comp[:1]
        mixed_fake = mixed_fake.detach().requires_grad_(True)
        nyquist_mirror_loss(mixed_fake, mixed_real).backward()
        mixed_scaled_grad_rms = mixed_fake.grad[0].pow(2).mean().sqrt().item() * mixed_real.size(0)
        self.assertGreater(mixed_scaled_grad_rms, solo_grad_rms * 0.7)

        # Group-delay / phase-dispersed mirrors (which cancel out across wide bands) must still be caught.
        delayed_mirror = torch.roll(mirror_comp, shifts=27, dims=-1)
        y_delayed = (wave + delayed_mirror).detach().requires_grad_(True)
        loss_delayed = nyquist_mirror_loss(y_delayed, wave)
        self.assertGreater(loss_delayed.item(), loss_mir.item() * 0.5)
        loss_delayed.backward()
        self.assertTrue(torch.isfinite(y_delayed.grad).all())
        self.assertGreater((y_delayed.grad * delayed_mirror).sum().item(), 0.0)

        # Gradient points cleanly toward removing the mirrored component without touching 0..Fs/4 voice,
        # and detached denominator prevents cheating by inflating HF noise power.
        loss_mir.backward()
        self.assertTrue(torch.isfinite(y_mirrored.grad).all())
        self.assertGreater((y_mirrored.grad * mirror_comp).sum().item(), 0.0)
        grad_spec = torch.fft.rfft(y_mirrored.grad.squeeze(1), dim=-1)
        n_half = grad_spec.size(-1) // 2
        lo_grad_energy = grad_spec[:, : n_half - 16].abs().pow(2).sum().item()
        hi_grad_energy = grad_spec[:, n_half + 16 :].abs().pow(2).sum().item()
        self.assertGreater(hi_grad_energy, lo_grad_energy * 20.0)

        # Pure low-frequency voice with zero HF and loud LF + near-silent HF (-106 dB) stay bounded
        # (center=False prevents reflect-padding boundary cusps from creating fake Nyquist mirrors).
        pure_lo = real_lo.detach().requires_grad_(True)
        loss_pure_lo = nyquist_mirror_loss(pure_lo, wave)
        self.assertEqual(loss_pure_lo.item(), 0.0)
        loss_pure_lo.backward()
        self.assertTrue(torch.isfinite(pure_lo.grad).all())
        self.assertEqual(pure_lo.grad.abs().max().item(), 0.0)

        quiet_hf = (real_lo + 1e-4 * mirror_comp).detach().requires_grad_(True)
        loss_quiet = nyquist_mirror_loss(quiet_hf, wave)
        loss_quiet.backward()
        self.assertTrue(torch.isfinite(quiet_hf.grad).all())
        self.assertLess(quiet_hf.grad.abs().max().item(), 1e-2)

        # Silence and short signals stay exact zero with finite gradients.
        silence = torch.zeros(2, 1, sr, requires_grad=True)
        loss_sil = nyquist_mirror_loss(silence, silence.detach())
        self.assertEqual(loss_sil.item(), 0.0)
        loss_sil.backward()
        self.assertTrue(torch.isfinite(silence.grad).all())

        short = torch.randn(2, 1, 128, requires_grad=True)
        loss_short = nyquist_mirror_loss(short, short.detach())
        self.assertEqual(loss_short.item(), 0.0)
        self.assertEqual(nyquist_mirror_energy(short).item(), 0.0)

    def test_trainer_lazy_r1_step_and_grad_accum_on_cpu(self):
        cfg = HParams(**json.loads(Path("rvc/configs/40000.json").read_text()))
        cfg.model.hidden_channels = cfg.model.inter_channels = 8
        cfg.model.filter_channels = 16
        cfg.model.upsample_initial_channel = 32
        cfg.model.n_layers = 1
        cfg.train.segment_size = 2400

        with tempfile.TemporaryDirectory() as tmp:
            args = parse_arguments([
                "--model-name", "anti_cheat_test", "--sample-rate", "40000", "--gpus", "0",
                "--total-steps", "20", "--save-every-steps", "20", "--batch-size", "1",
                "--v3-discriminator", "--full-msd", "--grad-accum-steps", "2",
            ])
            args.experiment_dir = Path(tmp)
            trainer = Trainer(0, 1, args, cfg, torch.device("cpu"))
            trainer.build_models(None)
            # Position right before a lazy R1 step (step 16) so R1 triggers on the update.
            trainer.global_step = MSD0_R1_INTERVAL - 1

            def make_batch(seed):
                g = torch.Generator().manual_seed(seed)
                frames = 40
                phone = torch.randn(1, frames, 768, generator=g)
                lengths = torch.tensor([frames], dtype=torch.long)
                pitch = torch.randint(1, 200, (1, frames), generator=g)
                pitchf = torch.full((1, frames), 180.0)
                spec = torch.rand(1, 1025, frames, generator=g)
                wave = torch.randn(1, 1, frames * cfg.data.hop_length, generator=g) * 0.2
                sid = torch.tensor([0], dtype=torch.long)
                return (phone, lengths, pitch, pitchf, spec, lengths, wave, lengths, sid)

            self.assertFalse(trainer.train_micro_step(make_batch(1), 0, 2))
            self.assertTrue(trainer.train_micro_step(make_batch(2), 1, 2))
            self.assertEqual(trainer.global_step, MSD0_R1_INTERVAL)
            self.assertFalse(any(trainer._skipped_steps.values()))
            self.assertTrue(torch.isfinite(trainer.loss_sums).all())
            self.assertIsNotNone(trainer._last_msd0_r1)
            self.assertTrue(torch.isfinite(trainer._last_msd0_r1))
            self.assertIsNotNone(trainer._last_nyquist_mirror)
            self.assertTrue(torch.isfinite(trainer._last_nyquist_mirror))

            diag = Trainer._discriminator_diagnostics(trainer.discriminator())
            self.assertIn("diag/msd0_conv_last_sv1", diag)
            self.assertIn("diag/msd0_conv_last_eff_rank", diag)
            self.assertIn("diag/disc_p_convs4_sv1", diag)


if __name__ == "__main__":
    unittest.main()
