import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch
import torch.nn.functional as F
import torchaudio

import core
from rvc.algorithm.commons import _safe_l2_norm, fused_add_tanh_sigmoid_multiply
from rvc.algorithm.discriminators import DiscriminatorP, DiscriminatorR, MultiPeriodDiscriminator
from rvc.algorithm.generators.refinegan import RefineGANGenerator
from rvc.algorithm.modules import WaveNet
from rvc.algorithm.normalization import LayerNorm
from rvc.algorithm import normalization as normalization_mod
from rvc.train.data_utils import TextAudioCollateMultiNSFsid
from rvc.train.mel_processing import MultiScaleMelSpectrogramLoss
from rvc.train.performance import compile_models
from rvc.train import train as train_mod
from rvc.train.train import (
    AsyncInferenceExporter,
    GeneratorEMA,
    Trainer,
    ddp_reduce_dtype,
    parse_arguments,
    parse_training_device_spec,
    resolve_train_dtype,
    resolve_training_devices,
    resolve_worker_precision,
)
from rvc.train.utils import HParams, _adapt_optimizer_state, _move_tpu_tensors_to_cpu
from shared.tpu import (
    DEFAULT_TPU_PAD_TO_FRAMES,
    _weight_norm_forward_tpu,
    fork_rng_context,
    reflect_pad_1d,
    seed_tpu_only,
    stft_magnitude_dft,
)


class TPUTrainingTests(unittest.TestCase):
    def test_parse_and_resolve_training_devices(self):
        self.assertEqual(parse_training_device_spec("tpu"), ("tpu", [None]))
        self.assertEqual(parse_training_device_spec("TPU:0"), ("tpu", [0]))
        self.assertEqual(parse_training_device_spec("tpu:3"), ("tpu", [3]))
        self.assertEqual(parse_training_device_spec("cpu"), ("cpu", [0]))
        self.assertEqual(parse_training_device_spec("-"), ("auto", [0]))
        self.assertEqual(parse_training_device_spec(""), ("auto", [0]))
        self.assertEqual(parse_training_device_spec("0-1"), ("cuda_or_auto", [0, 1]))

        for invalid in ("tpu:0-tpu:1", "tpu:-1", "tpu:abc", "-1"):
            with self.assertRaises(ValueError):
                parse_training_device_spec(invalid)

        with patch.object(train_mod, "tpu_available", return_value=True), patch.object(
            torch.cuda, "is_available", return_value=False
        ):
            self.assertEqual(resolve_training_devices("tpu"), ("tpu", [None]))
            self.assertEqual(resolve_training_devices("tpu:1"), ("tpu", [1]))
            self.assertEqual(resolve_training_devices("-"), ("tpu", [None]))
            self.assertEqual(resolve_training_devices("0"), ("tpu", [None]))
            self.assertEqual(resolve_training_devices("cpu"), ("cpu", [0]))
            with self.assertRaisesRegex(ValueError, "torchrun"):
                resolve_training_devices("0-1")

        with patch.object(train_mod, "tpu_available", return_value=False), patch.object(
            torch.cuda, "is_available", return_value=False
        ), patch.object(torch.backends.mps, "is_available", return_value=False):
            self.assertEqual(resolve_training_devices("-"), ("cpu", [0]))
            self.assertEqual(resolve_training_devices("0"), ("cpu", [0]))
            with self.assertRaisesRegex(RuntimeError, "TorchTPU"):
                resolve_training_devices("tpu")

    def test_tpu_precision_and_ddp_reduce_dtype(self):
        self.assertEqual(
            resolve_train_dtype(None, False, True, device_type="tpu"),
            (torch.bfloat16, torch.float16, []),
        )
        self.assertEqual(
            resolve_train_dtype("", False, True, device_type="tpu"),
            (torch.bfloat16, torch.float16, []),
        )
        self.assertEqual(
            resolve_train_dtype("bf16", False, True, device_type="tpu"),
            (torch.bfloat16, torch.float16, []),
        )
        self.assertEqual(
            resolve_train_dtype("fp16", False, True, device_type="tpu"),
            (torch.bfloat16, torch.float16, []),
        )
        self.assertEqual(
            resolve_train_dtype("fp32", False, True, device_type="tpu"),
            (torch.float32, torch.float32, []),
        )
        self.assertEqual(
            resolve_train_dtype("bf16", False, False, device_type="tpu"),
            (torch.float32, torch.float32, []),
        )
        self.assertEqual(
            resolve_train_dtype(None, False, False, device_type="tpu"),
            (torch.float32, torch.float32, []),
        )
        # Non-TPU with unset precision remains FP32.
        self.assertEqual(
            resolve_train_dtype(None, True, True),
            (torch.float32, torch.float32, []),
        )

        args = parse_arguments(
            [
                "--model-name",
                "tpu_test",
                "--sample-rate",
                "40000",
                "--total-steps",
                "10",
                "--save-every-steps",
                "5",
                "--gpus",
                "tpu",
            ]
        )
        args.configured_precision = "fp16"
        with patch.object(train_mod, "tpu_bf16_supported", return_value=True):
            resolve_worker_precision(0, 1, args, "tpu", [None])
        self.assertEqual(args.train_dtype, torch.bfloat16)
        self.assertEqual(args.export_dtype, torch.float16)
        self.assertEqual(args.reduce_dtype, torch.float32)

        args.ddp_reduce_dtype = "auto"
        self.assertEqual(
            ddp_reduce_dtype(args, [None, None], device_type="tpu"),
            torch.bfloat16,
        )
        args.ddp_reduce_dtype = "fp32"
        self.assertEqual(
            ddp_reduce_dtype(args, [None, None], device_type="tpu"),
            torch.float32,
        )
        args.ddp_reduce_dtype = "fp16"
        with self.assertRaisesRegex(ValueError, "FP16 gradient communication"):
            ddp_reduce_dtype(args, [None, None], device_type="tpu")

    def test_reflect_pad_1d_forward_and_backward_parity(self):
        torch.manual_seed(0)
        for shape, pads in (
            ((2, 32), (0, 5)),
            ((2, 32), (4, 0)),
            ((2, 32), (7, 7)),
            ((2, 1, 64), (0, 11)),
            ((2, 3, 64), (16, 16)),
        ):
            x1 = torch.randn(shape, requires_grad=True)
            x2 = x1.detach().clone().requires_grad_(True)
            if x1.ndim == 2:
                expected = F.pad(x1.unsqueeze(1), pads, mode="reflect").squeeze(1)
            else:
                expected = F.pad(x1, pads, mode="reflect")
            actual = reflect_pad_1d(x2, pads[0], pads[1])
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)

            grad_out = torch.randn_like(expected)
            (expected * grad_out).sum().backward()
            (actual * grad_out).sum().backward()
            torch.testing.assert_close(x2.grad, x1.grad, atol=1e-6, rtol=1e-6)

    def test_stft_magnitude_dft_forward_and_backward_parity(self):
        torch.manual_seed(1)
        configs = [
            (1024, 320, 1024, "hann", False, 10240),
            (2048, 400, 2048, "hann", False, 12800),
            (2048, 480, 2048, "hann", False, 17280),
            (1024, 120, 600, "ones", False, 12800),
            (2048, 240, 1200, "ones", False, 12800),
            (512, 50, 240, "ones", False, 12800),
            (32, 8, 32, "hann", True, 4096),
            (256, 64, 256, "hann", True, 4096),
            (2048, 512, 2048, "hann", True, 12800),
        ]
        for n_fft, hop, win, win_type, center, seg in configs:
            with self.subTest(
                n_fft=n_fft, hop=hop, win=win, win_type=win_type, center=center
            ):
                y1 = torch.randn(2, seg, requires_grad=True)
                y2 = y1.detach().clone().requires_grad_(True)
                window = (
                    torch.hann_window(win) if win_type == "hann" else torch.ones(win)
                )
                if not center:
                    pad = int((n_fft - hop) / 2)
                    y1_in = F.pad(y1.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
                    y2_in = reflect_pad_1d(y2, pad, pad)
                else:
                    y1_in, y2_in = y1, y2

                stft_ref = torch.stft(
                    y1_in,
                    n_fft=n_fft,
                    hop_length=hop,
                    win_length=win,
                    window=window,
                    center=center,
                    pad_mode="reflect",
                    normalized=False,
                    onesided=True,
                    return_complex=True,
                )
                mag_ref = torch.sqrt(stft_ref.real.pow(2) + stft_ref.imag.pow(2) + 1e-6)
                mag_dft = stft_magnitude_dft(
                    y2_in,
                    n_fft=n_fft,
                    hop_size=hop,
                    win_size=win,
                    window_type=win_type,
                    center=center,
                )
                self.assertEqual(mag_dft.shape, mag_ref.shape)
                torch.testing.assert_close(mag_dft, mag_ref, atol=5e-4, rtol=5e-4)

                grad_out = torch.randn_like(mag_ref)
                (mag_ref * grad_out).sum().backward()
                (mag_dft * grad_out).sum().backward()
                torch.testing.assert_close(y2.grad, y1.grad, atol=1e-3, rtol=1e-3)

    def test_weight_norm_fallback_backward_and_zero_safety(self):
        torch.manual_seed(2)
        for shape, dim in (((16, 8, 5), 0), ((16, 8, 12), 2), ((8, 4), None)):
            v1 = torch.randn(shape, requires_grad=True)
            v2 = v1.detach().clone().requires_grad_(True)
            if dim is None:
                g1 = torch.randn((), requires_grad=True)
            else:
                g_shape = [1] * len(shape)
                g_shape[dim] = shape[dim]
                g1 = torch.randn(g_shape, requires_grad=True)
            g2 = g1.detach().clone().requires_grad_(True)

            out1 = torch._weight_norm(v1, g1, -1 if dim is None else dim)
            out2 = _weight_norm_forward_tpu(v2, g2, dim)
            torch.testing.assert_close(out2, out1, atol=1e-5, rtol=1e-5)

            grad_out = torch.randn_like(out1)
            (out1 * grad_out).sum().backward()
            (out2 * grad_out).sum().backward()
            torch.testing.assert_close(v2.grad, v1.grad, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(g2.grad, g1.grad, atol=1e-5, rtol=1e-5)

        # Ensure zero direction vectors never produce NaN gradients.
        v_zero = torch.zeros(4, 3, 5, requires_grad=True)
        g_one = torch.ones(4, 1, 1, requires_grad=True)
        out = _weight_norm_forward_tpu(v_zero, g_one, 0)
        out.sum().backward()
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue(torch.isfinite(v_zero.grad).all())
        self.assertTrue(torch.isfinite(g_one.grad).all())

    def test_refinegan_tpu_resample_matches_torchaudio(self):
        torch.manual_seed(3)
        gen = RefineGANGenerator(
            sample_rate=32000,
            upsample_rates=(8, 8, 2, 2),
            num_mels=16,
            upsample_initial_channel=32,
        )
        for old_size, new_size in gen.df0:
            f0_size = 32
            x1 = torch.randn(2, 16, f0_size * old_size, requires_grad=True)
            x2 = x1.detach().clone().requires_grad_(True)
            y1 = torchaudio.functional.resample(
                x1.float().contiguous(),
                orig_freq=int(f0_size * old_size),
                new_freq=int(f0_size * new_size),
                lowpass_filter_width=64,
                rolloff=0.9475937167399596,
                resampling_method="sinc_interp_kaiser",
                beta=14.769656459379492,
            )
            y2 = gen._resample_tpu(x2, int(f0_size * old_size), int(f0_size * new_size))
            torch.testing.assert_close(y2, y1, atol=1e-5, rtol=1e-5)

            grad_out = torch.randn_like(y1)
            (y1 * grad_out).sum().backward()
            (y2 * grad_out).sum().backward()
            torch.testing.assert_close(x2.grad, x1.grad, atol=1e-5, rtol=1e-5)

        # Identity resampling (orig_freq == new_freq) must be a no-op like torchaudio.
        x_id = torch.randn(2, 16, 64)
        torch.testing.assert_close(
            gen._resample_tpu(x_id, 64, 64),
            torchaudio.functional.resample(
                x_id,
                orig_freq=64,
                new_freq=64,
                lowpass_filter_width=64,
                rolloff=0.9475937167399596,
                resampling_method="sinc_interp_kaiser",
                beta=14.769656459379492,
            ),
            atol=0,
            rtol=0,
        )

    def test_multiscale_mel_loss_uses_python_float_log_base(self):
        loss_fn = MultiScaleMelSpectrogramLoss(sample_rate=32000)
        self.assertIsInstance(loss_fn.log_base, float)
        self.assertAlmostEqual(loss_fn.log_base, math.log(10.0), places=12)

    def test_ema_non_foreach_matches_foreach(self):
        torch.manual_seed(4)
        model_a = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Conv1d(4, 4, 3))
        model_b = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Conv1d(4, 4, 3))
        model_b.load_state_dict(model_a.state_dict())

        ema_foreach = GeneratorEMA(model_a, decay=0.99)
        ema_loop = GeneratorEMA(model_b, decay=0.99)
        ema_loop.use_foreach = False

        for _ in range(3):
            for p_a, p_b in zip(model_a.parameters(), model_b.parameters()):
                delta = torch.randn_like(p_a) * 0.1
                with torch.no_grad():
                    p_a.add_(delta)
                    p_b.add_(delta)
            ema_foreach.update()
            ema_loop.update()

        for key in ema_foreach.weights:
            torch.testing.assert_close(
                ema_loop.weights[key], ema_foreach.weights[key], atol=1e-6, rtol=1e-6
            )

    def test_collate_pad_to_frames_pads_wave_alongside_spec_and_phone(self):
        hop = 400
        collate = TextAudioCollateMultiNSFsid(
            defer_spec=False,
            filter_length=2048,
            hop_length=hop,
            pad_to_frames=128,
        )
        # Two items of lengths 140 and 110 frames -> padded to 256 frames.
        items = []
        for frames in (140, 110):
            spec = torch.randn(1025, frames)
            wav = torch.randn(1, frames * hop)
            phone = torch.randn(frames, 768)
            pitch = torch.randint(0, 256, (frames,))
            pitchf = torch.rand(frames)
            sid = torch.LongTensor([0])
            items.append((spec, wav, phone, pitch, pitchf, sid))

        batch = collate(items)
        phone_pad, phone_len, pitch_pad, pitchf_pad, spec_pad, spec_len, wave_pad, wave_len, _ = batch
        self.assertEqual(phone_pad.shape[1], 256)
        self.assertEqual(pitch_pad.shape[1], 256)
        self.assertEqual(pitchf_pad.shape[1], 256)
        self.assertEqual(spec_pad.shape[2], 256)
        self.assertEqual(wave_pad.shape[2], 256 * hop)
        self.assertEqual(phone_len.tolist(), [140, 110])
        self.assertEqual(spec_len.tolist(), [140, 110])
        self.assertEqual(wave_len.tolist(), [140 * hop, 110 * hop])

    def test_compile_models_tpu_backend_wiring(self):
        gen = MagicMock()
        disc = MultiPeriodDiscriminator(version="v3")
        compile_calls = []

        def fake_compile(fn, **kwargs):
            compile_calls.append((fn.__name__, kwargs))
            return fn

        with patch.object(torch, "compile", side_effect=fake_compile):
            compile_models(gen, disc, target="both", cuda_graphs=False, backend="tpu")

        gen.dec.compile.assert_called_once_with(backend="tpu")
        self.assertEqual(len(compile_calls), len(disc.discriminators))
        for _, kwargs in compile_calls:
            self.assertEqual(kwargs, {"backend": "tpu"})

    def test_stage_synchronous_and_optimizer_state_adaptation(self):
        state = {
            "enc_p.weight": torch.randn(4, 4, dtype=torch.float32),
            "enc_q.weight": torch.randn(4, 4, dtype=torch.float32),
            "step_buf": torch.tensor(5, dtype=torch.int64),
        }
        staged = AsyncInferenceExporter._stage_synchronous(state, torch.float16)
        self.assertNotIn("enc_q.weight", staged)
        self.assertEqual(staged["enc_p.weight"].dtype, torch.float16)
        self.assertEqual(staged["enc_p.weight"].device.type, "cpu")
        self.assertEqual(staged["step_buf"].dtype, torch.int64)

        model = torch.nn.Linear(4, 2)
        opt_saved = torch.optim.AdamW(model.parameters(), fused=False, capturable=False)
        opt_target = torch.optim.AdamW(model.parameters(), fused=False, capturable=True)
        adapted = _adapt_optimizer_state(opt_saved.state_dict(), opt_target, model)
        self.assertTrue(adapted["param_groups"][0]["capturable"])

        nested = {"a": [torch.ones(2)], "b": (torch.zeros(2), 3)}
        moved = _move_tpu_tensors_to_cpu(nested)
        self.assertEqual(moved["b"][1], 3)

    def test_build_train_command_accepts_tpu_device(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            logs_dir = os.path.join(tmpdir, "logs", "tpu_model")
            os.makedirs(logs_dir, exist_ok=True)
            with open(os.path.join(logs_dir, "config.json"), "w", encoding="utf-8") as f:
                json.dump({"model": {"text_enc_hidden_dim": 768}}, f)
            cwd = os.getcwd()
            try:
                os.chdir(tmpdir)
                cmd = core._build_train_command(
                    model_name="tpu_model",
                    save_only_latest=True,
                    save_every_weights=True,
                    total_steps=100,
                    sample_rate=40000,
                    batch_size=4,
                    gpu="tpu",
                    pretrained=False,
                    cleanup=False,
                    torch_compile="both",
                )
            finally:
                os.chdir(cwd)
        self.assertIn("--gpus", cmd)
        self.assertEqual(cmd[cmd.index("--gpus") + 1], "tpu")
        self.assertEqual(cmd[cmd.index("--torch-compile") + 1], "both")

    def test_trainer_default_tpu_pad_and_step_smoke(self):
        args = parse_arguments(
            [
                "--model-name",
                "tpu_smoke",
                "--sample-rate",
                "40000",
                "--total-steps",
                "2",
                "--save-every-steps",
                "2",
                "--gpus",
                "cpu",
                "--ema-decay",
                "0.99",
                "--grad-clip-norm",
                "1.0",
                "--grad-accum-steps",
                "2",
                "--v3-discriminator",
                "--multiscale-mel-loss",
            ]
        )
        cfg = HParams(**json.loads(Path("rvc/configs/40000.json").read_text()))
        cfg.model.hidden_channels = cfg.model.inter_channels = 8
        cfg.model.filter_channels = 16
        cfg.model.upsample_initial_channel = 32
        cfg.model.n_layers = 1
        cfg.model.n_heads = 2
        cfg.model.spk_embed_dim = 1
        cfg.train.log_interval = 10

        with tempfile.TemporaryDirectory() as directory:
            args.experiment_dir = directory
            (Path(directory) / "model_info.json").write_text('{"speakers_id": 1}')

            trainer = Trainer(0, 1, args, cfg, torch.device("cpu"))
            trainer.build_models(None)
            for optimizer in (trainer.optim_g, trainer.optim_d):
                for group in optimizer.param_groups:
                    group.setdefault("initial_lr", group["lr"])
            self.assertEqual(trainer.pad_to_frames, 0)

            # Verify Trainer auto-defaults pad_to_frames to 128 on TPU devices.
            fake_tpu = MagicMock()
            fake_tpu.type = "tpu"
            with patch.object(torch, "zeros", return_value=torch.zeros(6)):
                tpu_trainer = Trainer(0, 1, args, cfg, fake_tpu)
            self.assertEqual(tpu_trainer.pad_to_frames, DEFAULT_TPU_PAD_TO_FRAMES)

            # Exercise one accumulated training step with EMA, clip, v3 disc, and multiscale mel.
            trainer.ema = GeneratorEMA(trainer.generator(), decay=0.99)
            trainer.ema.use_foreach = False
            hop = cfg.data.hop_length
            frames = trainer.segment_frames + 8
            spec_bins = cfg.data.filter_length // 2 + 1
            batch = [
                torch.randn(1, frames, 768),
                torch.LongTensor([frames]),
                torch.randint(0, 256, (1, frames)),
                torch.full((1, frames), 220.0),
                torch.rand(1, spec_bins, frames) + 1e-3,
                torch.LongTensor([frames]),
                torch.randn(1, 1, frames * hop) * 0.1,
                torch.LongTensor([frames * hop]),
                torch.LongTensor([0]),
            ]
            trainer.set_learning_rate(1)
            self.assertFalse(trainer.train_micro_step(batch, 0, 2))
            self.assertTrue(trainer.train_micro_step(batch, 1, 2))
            self.assertEqual(trainer.global_step, 1)
            self.assertEqual(trainer.ema.updates, 1)

    def test_wavenet_non_jit_tpu_formula_matches_jit(self):
        torch.manual_seed(5)
        wn = WaveNet(hidden_channels=8, kernel_size=3, dilation_rate=2, n_layers=3, gin_channels=4)
        x1 = torch.randn(2, 8, 24, requires_grad=True)
        x2 = x1.detach().clone().requires_grad_(True)
        mask = torch.ones(2, 1, 24)
        g1 = torch.randn(2, 4, 1, requires_grad=True)
        g2 = g1.detach().clone().requires_grad_(True)

        # Standard JIT path
        out_jit = wn(x1, mask, g=g1)
        grad_out = torch.randn_like(out_jit)
        (out_jit * grad_out).sum().backward()
        g_x1, g_g1 = x1.grad.clone(), g1.grad.clone()

        # Compute directly using the exact TPU branch formula
        wn.zero_grad()
        output = torch.zeros_like(x2)
        g_cond = wn.cond_layer(g2)
        h = x2
        for i in range(wn.n_layers):
            x_in = wn.in_layers[i](h)
            g_l = g_cond[:, i * 16 : (i + 1) * 16, :]
            in_act = x_in + g_l
            acts = torch.tanh(in_act[:, :8, :]) * torch.sigmoid(in_act[:, 8:, :])
            res_skip = wn.res_skip_layers[i](acts)
            if i < wn.n_layers - 1:
                h = (h + res_skip[:, :8, :]) * mask
                output = output + res_skip[:, 8:, :]
            else:
                output = output + res_skip
        out_tpu = output * mask
        torch.testing.assert_close(out_tpu, out_jit, atol=1e-6, rtol=1e-6)
        (out_tpu * grad_out).sum().backward()
        torch.testing.assert_close(x2.grad, g_x1, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(g2.grad, g_g1, atol=1e-6, rtol=1e-6)

        # Under BF16 autocast, TorchScript fused_add_tanh_sigmoid_multiply promotes
        # inputs to FP32 before add/tanh/sigmoid. Verify the TPU formula matches.
        x_bf = torch.full((1, 8, 4), 1.5, dtype=torch.bfloat16)
        g_bf = torch.full((1, 8, 1), 0.004, dtype=torch.bfloat16)
        n_ch = torch.IntTensor([4])
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            jit_bf = fused_add_tanh_sigmoid_multiply(x_bf, g_bf, n_ch)
            with torch.amp.autocast("cpu", enabled=False):
                in_act = x_bf.float() + g_bf.float()
                tpu_bf = torch.tanh(in_act[:, :4, :]) * torch.sigmoid(in_act[:, 4:, :])
        self.assertEqual(jit_bf.dtype, torch.float32)
        self.assertEqual(tpu_bf.dtype, torch.float32)
        torch.testing.assert_close(tpu_bf, jit_bf, atol=0, rtol=0)

    def test_safe_l2_norm_matches_get_total_norm_edge_cases(self):
        for grads in (
            [torch.tensor([3.0, 4.0]), torch.tensor([12.0])],
            [torch.zeros(4), torch.zeros(3)],
            [torch.tensor([float("inf"), 1.0]), torch.tensor([2.0])],
            [torch.tensor([float("nan"), 1.0]), torch.tensor([2.0])],
        ):
            expected = torch.nn.utils.get_total_norm(grads, norm_type=2.0, foreach=False)
            actual = _safe_l2_norm(torch.stack([_safe_l2_norm(g) for g in grads]))
            if torch.isnan(expected):
                self.assertTrue(torch.isnan(actual))
            elif torch.isinf(expected):
                self.assertTrue(torch.isinf(actual))
            else:
                torch.testing.assert_close(actual, expected, atol=0, rtol=1e-6)

        # Overflow/underflow-safe scaling keeps extreme finite norms exact.
        huge = [torch.tensor([3e30, 4e30]), torch.tensor([12e30])]
        tiny = [torch.tensor([3e-30, 4e-30]), torch.tensor([12e-30])]
        torch.testing.assert_close(
            _safe_l2_norm(torch.stack([_safe_l2_norm(g) for g in huge])),
            torch.tensor(13e30),
            atol=0,
            rtol=1e-6,
        )
        torch.testing.assert_close(
            _safe_l2_norm(torch.stack([_safe_l2_norm(g) for g in tiny])),
            torch.tensor(13e-30),
            atol=0,
            rtol=1e-6,
        )

    def test_tpu_fork_rng_context_and_seed_tpu_only(self):
        # Verify 0-arg get_rng_state / 1-arg set_rng_state works without TypeError.
        state_box = {"val": 100}
        fake_tpu_mod = MagicMock()
        fake_tpu_mod.get_rng_state.side_effect = lambda: state_box["val"]
        fake_tpu_mod.set_rng_state.side_effect = lambda s: state_box.__setitem__("val", s)
        fake_dev = MagicMock()
        fake_dev.type = "tpu"

        torch.manual_seed(42)
        expected_cpu_next = torch.rand(4)
        torch.manual_seed(42)
        with patch.object(torch, "tpu", fake_tpu_mod, create=True):
            with fork_rng_context(fake_dev):
                _ = torch.rand(10)
                state_box["val"] = 999
        self.assertEqual(state_box["val"], 100)
        torch.testing.assert_close(torch.rand(4), expected_cpu_next, atol=0, rtol=0)

        # Verify seed_tpu_only preserves CPU RNG state even when falling back to torch.manual_seed.
        torch.manual_seed(77)
        expected_after = torch.rand(4)
        torch.manual_seed(77)
        with patch.object(torch, "tpu", None, create=True):
            seed_tpu_only(123456)
        torch.testing.assert_close(torch.rand(4), expected_after, atol=0, rtol=0)

    def test_effective_conv_weight_moves_tpu_tensors_to_cpu_before_vector_norm(self):
        disc = DiscriminatorP(2)
        conv = disc.convs[-1]
        orig0 = conv.parametrizations.weight.original0
        orig1 = conv.parametrizations.weight.original1
        expected = Trainer._effective_conv_weight_2d(conv)

        class _FakeTpuTensor:
            def __init__(self, data):
                self._data = data
                self.device = MagicMock()
                self.device.type = "tpu"

            def detach(self):
                return self

            def cpu(self):
                return self._data

        fake_plist = MagicMock()
        fake_plist.original0 = _FakeTpuTensor(orig0.detach())
        fake_plist.original1 = _FakeTpuTensor(orig1.detach())
        fake_conv = MagicMock()
        fake_conv.parametrizations.weight = fake_plist

        actual = Trainer._effective_conv_weight_2d(fake_conv)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_layer_norm_tpu_fallback_matches_native_and_preserves_bf16(self):
        torch.manual_seed(0)
        ln_ref = LayerNorm(16)
        ln_tpu = LayerNorm(16)
        with torch.no_grad():
            ln_ref.gamma.uniform_(0.5, 1.5)
            ln_ref.beta.uniform_(-0.5, 0.5)
            ln_tpu.gamma.copy_(ln_ref.gamma)
            ln_tpu.beta.copy_(ln_ref.beta)

        # FP32 forward + backward parity.
        x1 = torch.randn(2, 16, 12, dtype=torch.float32, requires_grad=True)
        x2 = x1.detach().clone().requires_grad_(True)
        grad_out = torch.randn_like(x1)

        out_ref = ln_ref(x1)
        with patch.object(normalization_mod, "is_tpu_device", return_value=True), patch.object(
            torch.nn.functional,
            "layer_norm",
            side_effect=AssertionError("TPU LayerNorm should not call F.layer_norm"),
        ):
            out_tpu = ln_tpu(x2)

        self.assertEqual(out_tpu.dtype, torch.float32)
        torch.testing.assert_close(out_tpu, out_ref, atol=1e-6, rtol=1e-6)
        (out_ref * grad_out).sum().backward()
        (out_tpu * grad_out).sum().backward()
        torch.testing.assert_close(x2.grad, x1.grad, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(ln_tpu.gamma.grad, ln_ref.gamma.grad, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(ln_tpu.beta.grad, ln_ref.beta.grad, atol=1e-5, rtol=1e-5)

        # Mixed BF16 activations with FP32 parameters under autocast stay in BF16
        # while avoiding native F.layer_norm lowering.
        ln_ref.zero_grad()
        ln_tpu.zero_grad()
        x1_bf = torch.randn(2, 16, 12, dtype=torch.bfloat16, requires_grad=True)
        x2_bf = x1_bf.detach().clone().requires_grad_(True)
        grad_bf = torch.randn_like(x1_bf)

        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            out_ref_bf = F.layer_norm(
                x1_bf.transpose(1, -1).float(),
                (16,),
                ln_ref.gamma.float(),
                ln_ref.beta.float(),
                ln_ref.eps,
            ).to(torch.bfloat16).transpose(1, -1)
            with patch.object(normalization_mod, "is_tpu_device", return_value=True), patch.object(
                torch.nn.functional,
                "layer_norm",
                side_effect=AssertionError("TPU LayerNorm should not call F.layer_norm"),
            ):
                out_tpu_bf = ln_tpu(x2_bf)

        self.assertEqual(out_tpu_bf.dtype, torch.bfloat16)
        torch.testing.assert_close(out_tpu_bf, out_ref_bf, atol=1e-2, rtol=1e-2)
        (out_ref_bf * grad_bf).sum().backward()
        (out_tpu_bf * grad_bf).sum().backward()
        self.assertEqual(x2_bf.grad.dtype, torch.bfloat16)
        self.assertEqual(ln_tpu.gamma.grad.dtype, torch.float32)
        self.assertEqual(ln_tpu.beta.grad.dtype, torch.float32)
        torch.testing.assert_close(x2_bf.grad, x1_bf.grad, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(ln_tpu.gamma.grad, ln_ref.gamma.grad, atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(ln_tpu.beta.grad, ln_ref.beta.grad, atol=1e-3, rtol=1e-3)

        # TorchScript export remains functional.
        scripted = torch.jit.script(ln_ref)
        x_eval = torch.randn(2, 16, 12)
        torch.testing.assert_close(scripted(x_eval), ln_ref(x_eval), atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
