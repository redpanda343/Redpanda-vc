import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from click.testing import CliRunner

from rvc.algorithm.discriminators import MultiPeriodDiscriminator
from rvc.train.losses import feature_loss, generator_loss
from rvc.train.train import (
    discriminator_checkpoint_info,
    parse_arguments,
    resolve_discriminator_checkpoint,
)


class FullMSDTests(unittest.TestCase):
    def test_full_msd_inputs_outputs_and_gradients(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        model = MultiPeriodDiscriminator(version="v3", full_msd=True, checkpointing=True)
        real = torch.randn(1, 1, 2048)
        fake = torch.randn_like(real, requires_grad=True)
        inputs = []
        for branch in model.discriminators:
            branch.register_forward_pre_hook(lambda _, args: inputs.append(args[0]))

        real_scores, fake_scores, real_maps, fake_maps = model(real, fake)
        for outputs in (real_scores, fake_scores, real_maps, fake_maps):
            self.assertEqual(len(outputs), 11)
        for i, branch in enumerate(model.discriminators[:3]):
            self.assertEqual(
                [c.out_channels for c in branch.convs],
                [128, 128, 256, 512, 1024, 1024, 1024],
            )
            self.assertEqual([c.stride[0] for c in branch.convs], [1, 2, 2, 4, 4, 1, 1])
            self.assertEqual([c.groups for c in branch.convs], [1, 4, 16, 16, 16, 16, 1])
            for conv in [*branch.convs, branch.conv_post]:
                self.assertTrue(hasattr(conv.parametrizations.weight, "original0"))
                self.assertFalse(hasattr(conv.parametrizations.weight, "original"))
            self.assertEqual(len(real_maps[i]), 8)
            self.assertEqual(len(fake_maps[i]), 8)
        self.assertEqual([s.size(1) for s in fake_scores[:3]], [32, 17, 9])
        for offset, raw in enumerate((real, fake)):
            half = F.avg_pool1d(raw, 4, 2, 2)
            quarter = F.avg_pool1d(half, 4, 2, 2)
            expected = [raw, half, quarter] + [raw] * 8
            for actual, target in zip(inputs[offset::2], expected, strict=True):
                torch.testing.assert_close(actual, target)

        loss = generator_loss(fake_scores[:3])[0] + feature_loss(real_maps[:3], fake_maps[:3])
        loss.backward()
        self.assertTrue(fake.grad.isfinite().all())
        self.assertGreater(fake.grad.norm().item(), 0)
        for branch in model.discriminators[:3]:
            self.assertIsNotNone(branch.conv_post.bias.grad)

    def test_checkpoint_layouts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "D_1.pth"
            for version in ("v1", "v2", "v3"):
                for full in (True, False):
                    with self.subTest(version=version, full=full), torch.device("meta"):
                        model = MultiPeriodDiscriminator(version=version, full_msd=full)
                        torch.save({"model": model.state_dict()}, path)
                        info = discriminator_checkpoint_info(path)
                        self.assertEqual(info.version, version)
                        self.assertEqual(info.full_msd, full)

    def test_incompatible_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "D_1.pth"
            with torch.device("meta"):
                compact = MultiPeriodDiscriminator(version="v3")
                torch.save({"model": compact.state_dict()}, path)
            args = parse_arguments([
                "--model-name", "msd_test", "--sample-rate", "40000", "--benchmark",
                "--total-steps", "1", "--full-msd", "--v3-discriminator",
                "--default-pretrained",
            ])
            args.pretrained_d = path
            resolve_discriminator_checkpoint(args, None, rank=0)
            self.assertEqual(args.pretrained_d, "")
            with self.assertRaisesRegex(ValueError, "full HiFi-GAN MSD"):
                resolve_discriminator_checkpoint(args, path, rank=0)
            args.default_pretrained = False
            args.pretrained_d = path
            with self.assertRaisesRegex(ValueError, "full HiFi-GAN MSD"):
                resolve_discriminator_checkpoint(args, None, rank=0)

    def test_cli_opt_in(self):
        import core

        for flags in ([], ["--full-msd"]):
            with patch("core.subprocess.run") as run:
                run.return_value.returncode = 0
                result = CliRunner().invoke(core.cli, [
                    "train", "--model-name", "msd_test", "--sample-rate", "40000", *flags,
                ])
                self.assertEqual(result.exit_code, 0, result.output)
                args = parse_arguments(run.call_args.args[0][2:])
                self.assertEqual(args.full_msd, bool(flags))
                self.assertEqual(args.disc_version, "v2")

    def test_webui_opt_in(self):
        import gradio as gr
        from tabs.train.rvc import rvc_train_tab

        with gr.Blocks(analytics_enabled=False) as ui:
            rvc_train_tab()
        callback = next(fn for fn in ui.fns.values() if fn.name == "start_training")
        values = {c.label: c.value for c in callback.inputs}
        self.assertFalse(values["Full HiFi-GAN MSD"])
        values.update({"GPU Number": "0", "Full HiFi-GAN MSD": True, "V3 Discriminator": True})
        with patch("core.start_training", return_value="Started") as start:
            callback.fn(*(values[c.label] for c in callback.inputs))
        args = parse_arguments(start.call_args.args[0][2:])
        self.assertTrue(args.full_msd)
        self.assertEqual(args.disc_version, "v3")
        self.assertFalse(args.multiscale_mel_loss)
