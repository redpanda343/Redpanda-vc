"""Regression checks for the standard RVC path (WebUI revision 9966554)."""

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from rvc.algorithm.attentions import MultiHeadAttention
from rvc.algorithm.discriminators import DiscriminatorP, DiscriminatorS
from rvc.algorithm.encoders import PosteriorEncoder
from rvc.train.losses import feature_loss, kl_loss
from rvc.train.mel_processing import spec_to_mel_torch, spectrogram_torch
from rvc.train.train import Trainer, build_optimizer_param_groups, parse_arguments
from rvc.train.utils import HParams, _adapt_optimizer_state


class RVCAlgorithmTests(unittest.TestCase):
    def test_nsf_gain_only_initialized_for_scratch_generators(self):
        args = parse_arguments([
            "--model-name", "test", "--sample-rate", "40000", "--total-steps", "1",
            "--benchmark",
        ])
        cfg = HParams(**json.loads(Path("rvc/configs/40000.json").read_text()))
        cfg.model.hidden_channels = cfg.model.inter_channels = 8
        cfg.model.filter_channels = cfg.model.upsample_initial_channel = 32
        cfg.model.spk_embed_dim = 1

        def build(pretrained="", resume=None):
            args.pretrained_g = pretrained
            torch.random.default_generator.manual_seed(cfg.train.seed)
            trainer = Trainer(0, 1, args, cfg, torch.device("cpu"))
            trainer.build_models(resume)
            return trainer.generator().dec.m_source.l_linear

        with (
            tempfile.TemporaryDirectory() as directory,
            torch.random.fork_rng(devices=[]),
            patch(
                "rvc.algorithm.discriminators.MultiPeriodDiscriminator",
                return_value=torch.nn.Linear(1, 1),
            ),
        ):
            args.experiment_dir = directory
            (Path(directory) / "model_info.json").write_text('{"speakers_id": 1}')
            checkpoint = Path(directory) / "G_1.pth"
            torch.save({"model": {"emb_g.weight": torch.zeros(1, 256)}}, checkpoint)
            pretrained = build(pretrained=str(checkpoint))
            resumed = build(resume=checkpoint)
            torch.testing.assert_close(resumed.weight, pretrained.weight)
            self.assertNotAlmostEqual(pretrained.weight.item(), -0.8)
            for path in ("", "None"):
                fresh = build(pretrained=path)
                self.assertAlmostEqual(fresh.weight.item(), -0.8)
                self.assertTrue(fresh.weight.requires_grad)
                torch.testing.assert_close(fresh.bias, pretrained.bias)

    def test_discriminators_receive_raw_waveform(self):
        wave = torch.full((1, 1, 257), 0.25)
        for disc in (DiscriminatorS(), DiscriminatorP(3)):
            with self.subTest(discriminator=type(disc).__name__), torch.no_grad():
                _, maps = disc(wave)
                x = wave
                if isinstance(disc, DiscriminatorP):
                    x = torch.nn.functional.pad(x, (0, 1), mode="reflect").view(1, 1, -1, 3)
                expected = torch.nn.functional.leaky_relu(disc.convs[0](x), 0.1)
                torch.testing.assert_close(maps[0], expected)

    def test_posterior_and_kl_use_unclipped_log_scales(self):
        encoder = PosteriorEncoder(1, 1, 2, 3, 1, 1)
        with torch.no_grad():
            encoder.proj.weight.zero_()
            encoder.proj.bias.copy_(torch.tensor([0.0, 7.0]))
            x = torch.zeros(1, 1, 2)
            _, _, logs_q, mask = encoder(x, torch.tensor([1]))
        torch.testing.assert_close(logs_q, 7.0 * mask)
        logs_p = -6.0 * mask
        expected = -6.0 - 7.0 - 0.5 + 0.5 * math.exp(12.0)
        loss = kl_loss(torch.ones_like(x), logs_q, x, logs_p, mask)
        torch.testing.assert_close(loss, torch.tensor(expected))
        torch.testing.assert_close(kl_loss(torch.ones_like(x), logs_q, x, logs_p, mask, 2), loss / 2)

    def test_feature_matching_detaches_real_maps_before_subtraction(self):
        real = torch.tensor([60000.0], dtype=torch.float16, requires_grad=True)
        fake = torch.tensor([-60000.0], dtype=torch.float16, requires_grad=True)
        loss = feature_loss([[real]], [[fake]])
        self.assertEqual(loss.item(), 240000.0)
        loss.backward()
        self.assertIsNone(real.grad)
        self.assertEqual(fake.grad.item(), -2.0)

    def test_spectral_floors(self):
        spec = spectrogram_torch(torch.zeros(1, 1280), 1024, 320, 1024)
        torch.testing.assert_close(spec, torch.full_like(spec, 1e-3))
        mel = spec_to_mel_torch(torch.zeros_like(spec), 1024, 80, 32000, 0.0, None)
        torch.testing.assert_close(mel, torch.full_like(mel, math.log(1e-5)))

    def test_relative_attention_offsets(self):
        for length in (1, 3, 15):
            x = torch.arange(length * length).view(1, 1, length, length)
            rel = MultiHeadAttention._absolute_to_relative(x)
            for row in range(length):
                start = length - 1 - row
                self.assertTrue(torch.equal(rel[0, 0, row, start:start + length], x[0, 0, row]))
            self.assertTrue(torch.equal(MultiHeadAttention._relative_to_absolute(rel), x))

    def test_training_defaults_and_optimizer_resume(self):
        args = parse_arguments([
            "--model-name", "test", "--sample-rate", "32000", "--total-steps", "1", "--benchmark"
        ])
        self.assertEqual((args.batch_size, args.warmup_steps, args.ema_decay), (4, 0, 0))
        for name in ("v1/40k", "32000", "40000", "48000"):
            config = json.loads(Path(f"rvc/configs/{name}.json").read_text())
            self.assertEqual(config["train"]["eps"], 1e-9)

        model = torch.nn.Sequential(torch.nn.Embedding(3, 4), torch.nn.Linear(4, 2))
        opt = torch.optim.AdamW(build_optimizer_param_groups(model), eps=1e-9)
        reference = torch.optim.AdamW(model.parameters(), eps=1e-9)
        model(torch.tensor([1])).sum().backward()
        reference.step()
        state = _adapt_optimizer_state(reference.state_dict(), opt, model)
        opt.load_state_dict(state)
        for group in opt.param_groups:
            self.assertEqual(group["weight_decay"], 0.01)
            self.assertEqual(group["eps"], 1e-9)
            for param in group["params"]:
                torch.testing.assert_close(opt.state[param], reference.state[param])


if __name__ == "__main__":
    unittest.main()
