"""CPU checks for the optional Linux training paths."""

import contextlib
import io
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from rvc.algorithm.synthesizers import Synthesizer
from rvc.train.data_utils import TextAudioCollateMultiNSFsid
from rvc.train.mel_processing import spectrogram_torch
from rvc.train.performance import (
    compile_models,
    enable_nccl_diagnostics,
    report_nccl_peers,
    tune_bucket_size,
)
from rvc.train.train import Trainer, parse_arguments


class TrainingPerformanceTests(unittest.TestCase):
    def test_audio_only_matches_training_and_preserves_rng(self):
        for dropout in (0.0, 0.2):
            model = Synthesizer(
                17, 8, 8, 8, 16, 2, 1, 3, dropout, "1", [3], [[1, 3, 5]],
                [4], 16, [8], 1, 4, 40000, True, text_enc_hidden_dim=8,
            )
            lengths = torch.tensor([20, 16])
            inputs = (
                torch.randn(2, 20, 8), lengths, torch.ones(2, 20, dtype=torch.long),
                torch.full((2, 20), 120.0), torch.rand(2, 17, 20), lengths,
                torch.zeros(2, dtype=torch.long),
            )
            with torch.random.fork_rng(devices=[]):
                expected = model(*inputs)[:2]
                expected_state = torch.get_rng_state()
            with (
                patch.object(model.enc_p, "forward", wraps=model.enc_p.forward) as prior,
                patch.object(model.flow, "forward", wraps=model.flow.forward) as flow,
            ):
                actual = model.discriminator_audio(*inputs)
            flow.assert_not_called()
            self.assertEqual(prior.call_count, int(dropout > 0))
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(torch.get_rng_state(), expected_state)

    def test_compile_targets_preserve_parameters_and_checkpoint_keys(self):
        for target in ("off", "decoder", "discriminator", "both"):
            g = nn.Module()
            g.dec = nn.Linear(2, 2)
            d = nn.Linear(2, 1)
            before = (g.state_dict(), d.state_dict())
            weights = (g.dec.weight, d.weight)
            with patch("torch.compile", side_effect=lambda fn, **kwargs: fn) as compiler:
                compile_models(g, d, target, cuda_graphs=True)
            targets = [call.args[0].__self__ for call in compiler.call_args_list]
            self.assertEqual(g.dec in targets, target in ("decoder", "both"))
            self.assertEqual(d in targets, target in ("discriminator", "both"))
            for call in compiler.call_args_list:
                self.assertEqual(call.kwargs["mode"], "reduce-overhead")
            g.load_state_dict(before[0], strict=True)
            d.load_state_dict(before[1], strict=True)
            self.assertIs(g.dec.weight, weights[0])
            self.assertIs(d.weight, weights[1])

    def test_aligned_padding_preserves_stft_lengths_and_caps(self):
        n_fft, hop = 16, 4
        data = SimpleNamespace(filter_length=n_fft, win_length=n_fft, hop_length=hop)
        trainer = SimpleNamespace(
            config=SimpleNamespace(data=data), device=torch.device("cpu"), defer_spec=True
        )
        wavs = [torch.randn(1, length * hop) for length in (5, 3)]
        refs = [spectrogram_torch(w, n_fft, hop, n_fft).squeeze(0) for w in wavs]
        for deferred in (False, True):
            rows = []
            for wav, ref in zip(wavs, refs):
                size = ref.size(-1)
                spec = nn.functional.pad(wav, (6, 6), mode="reflect") if deferred else ref
                rows.append((spec, wav, torch.ones(size, 2), torch.ones(size).long(),
                             torch.ones(size), torch.tensor([0])))
            for budget, target in ((None, 8), (12, 6), (8, 5)):
                collate = TextAudioCollateMultiNSFsid(
                    defer_spec=deferred, filter_length=n_fft, hop_length=hop,
                    pad_to_frames=4, max_frames=budget,
                )
                batch = collate(rows)
                spec = Trainer.prepare_spec(trainer, batch[4], batch[5]) if deferred else batch[4]
                self.assertEqual(batch[1].tolist(), [5, 3])
                self.assertEqual(batch[5].tolist(), [5, 3])
                self.assertEqual(spec.size(-1), target)
                self.assertEqual(batch[0].size(1), target)
                for index, ref in enumerate(refs):
                    torch.testing.assert_close(spec[index, :, :ref.size(-1)], ref)
                    self.assertFalse(spec[index, :, ref.size(-1):].any())

    def test_tuning_selects_fastest_without_changing_training_args(self):
        args = SimpleNamespace(ddp_bucket_cap_mb=50, total_steps=200, cleanup=True,
                               ddp_autotune=True, benchmark=False)
        original = vars(args).copy()
        trials = []

        def launch(trial):
            self.assertTrue(trial.benchmark)
            self.assertFalse(trial.cleanup or trial.ddp_autotune)
            trials.append(trial.ddp_bucket_cap_mb)
            return {50: 99.0, 25: 124.0, 16: 121.0}[trial.ddp_bucket_cap_mb]

        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(tune_bucket_size(args, launch), 25)
        self.assertCountEqual(trials, [16, 25, 50])
        self.assertEqual(vars(args), original)

    def test_diagnostics_without_nvidia_smi(self):
        with (
            patch.dict(os.environ, {"NCCL_DEBUG": "WARN"}),
            patch("subprocess.run", side_effect=FileNotFoundError),
            patch.object(torch.cuda.nccl, "version", return_value=(2, 25, 1)),
            patch.object(torch.cuda, "can_device_access_peer", return_value=False) as peer,
            contextlib.redirect_stdout(io.StringIO()) as log,
        ):
            enable_nccl_diagnostics()
            self.assertEqual(os.environ["NCCL_DEBUG"], "WARN")
            report_nccl_peers([2, 0], ["A", "B"])
            peer.assert_called_with(2, 0)
            self.assertIn("limited", log.getvalue())

    def test_training_options(self):
        base = ["--model-name", "test", "--sample-rate", "40000", "--total-steps", "2",
                "--benchmark"]
        self.assertEqual(parse_arguments(base).torch_compile, "off")
        selected = parse_arguments(base + [
            "--torch-compile", "both", "--cuda-graphs", "--cudnn-benchmark",
            "--allow-tf32", "--pad-to-frames", "32", "--ddp-autotune", "--nccl-diagnostics",
        ])
        self.assertTrue(selected.cuda_graphs and selected.cudnn_benchmark and selected.allow_tf32)
        self.assertTrue(selected.ddp_autotune and selected.nccl_diagnostics)
        self.assertEqual(selected.pad_to_frames, 32)
        for extra in (["--cuda-graphs"], ["--pad-to-frames", "-1"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_arguments(base + extra)


if __name__ == "__main__":
    unittest.main()
