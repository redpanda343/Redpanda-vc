import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from rvc.algorithm.attentions import MultiHeadAttention
from rvc.algorithm.discriminators import (
    DiscriminatorP,
    DiscriminatorR,
    DiscriminatorS,
)
from rvc.algorithm.generators.hifigan import HiFiGANGenerator
from rvc.algorithm.generators.hifigan_nsf import HiFiGANNSFGenerator
from rvc.algorithm.generators.refinegan import RefineGANGenerator
from rvc.train.train import (
    FP16_D_INIT_SCALE,
    FP16_G_INIT_SCALE,
    FP16_MAX_SCALE,
    FP16_MIN_SCALE,
    Trainer,
    ddp_reduce_dtype,
    parse_arguments,
)
from rvc.train.utils import HParams, load_checkpoint, save_checkpoint


class FP16StabilityTests(unittest.TestCase):
    def test_ddp_reduce_dtype_avoids_auto_fp16_overflow(self):
        with patch("rvc.train.train.sys.platform", "linux"), patch(
            "rvc.train.train.dist.is_nccl_available", return_value=True
        ), patch("rvc.train.train.torch.cuda.nccl.version", return_value=(2, 18, 0)):
            args = parse_arguments([
                "--model-name", "fp16_ddp", "--sample-rate", "22000",
                "--total-steps", "1", "--save-every-steps", "1",
            ])
            args.train_dtype = torch.float16
            # Non-BF16 multi-GPU auto should keep FP32 reduction instead of overflowing scaled FP16 grads.
            self.assertEqual(
                ddp_reduce_dtype(args, [0, 1], capabilities=[(7, 5), (7, 5)]),
                torch.float32,
            )
            # BF16-capable GPUs still use BF16 reduction.
            self.assertEqual(
                ddp_reduce_dtype(args, [0, 1], capabilities=[(8, 0), (8, 0)]),
                torch.bfloat16,
            )
            # Explicit --ddp-reduce-dtype fp16 remains honored.
            args.ddp_reduce_dtype = "fp16"
            self.assertEqual(
                ddp_reduce_dtype(args, [0, 1], capabilities=[(7, 5), (7, 5)]),
                torch.float16,
            )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for FP16 autocast tests")
    def test_attention_fp16_large_activations_and_half_inference(self):
        device = torch.device("cuda:0")
        torch.manual_seed(0)
        attn = MultiHeadAttention(64, 64, 2, window_size=10).to(device)
        q = torch.randn(1, 64, 64, device=device) * 400.0
        mask = torch.ones(1, 1, 64, 64, device=device)

        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = attn(q, q, mask)
        self.assertTrue(torch.isfinite(out).all())

        # Pure .half() inference without autocast must also succeed.
        attn_half = MultiHeadAttention(64, 64, 2, window_size=10).to(device).half().eval()
        with torch.no_grad():
            out_half = attn_half(q.half() * 0.01, q.half() * 0.01, mask.half())
        self.assertEqual(out_half.dtype, torch.float16)
        self.assertTrue(torch.isfinite(out_half).all())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for FP16 autocast tests")
    def test_vocoders_emit_fp32_under_fp16_autocast_and_support_half_inference(self):
        device = torch.device("cuda:0")
        torch.manual_seed(0)

        hifi_nsf = HiFiGANNSFGenerator(
            initial_channel=8,
            resblock_kernel_sizes=[3],
            resblock_dilation_sizes=[[1, 3]],
            upsample_rates=[4, 2],
            upsample_initial_channel=16,
            upsample_kernel_sizes=[8, 4],
            gin_channels=8,
            sr=16000,
        ).to(device)
        x = torch.randn(1, 8, 16, device=device)
        f0 = torch.full((1, 16), 220.0, device=device)
        g = torch.randn(1, 8, 1, device=device)

        with torch.amp.autocast("cuda", dtype=torch.float16):
            y_nsf = hifi_nsf(x, f0, g)
        self.assertEqual(y_nsf.dtype, torch.float32)
        self.assertTrue(torch.isfinite(y_nsf).all())

        # A sharp gradient spike (> FP16 max 65504) on y_hat must stay finite in FP32
        # instead of overflowing to inf at the waveform boundary.
        grad_spike = torch.zeros_like(y_nsf)
        grad_spike[..., 0] = 100000.0
        y_nsf.backward(grad_spike)
        self.assertTrue(torch.isfinite(hifi_nsf.conv_post.weight.grad).all())
        self.assertTrue(torch.isfinite(hifi_nsf.m_source.l_linear.bias.grad).all())

        # Direct long-sequence backward on SourceModuleHnNSF must stay finite under FP16 autocast.
        hifi_nsf.m_source.zero_grad(set_to_none=True)
        long_f0 = torch.full((2, 100), 220.0, device=device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            src, _, _ = hifi_nsf.m_source(long_f0, upsample_factor=220)
        self.assertEqual(src.dtype, torch.float32)
        src.backward(torch.full_like(src, 10.0))
        self.assertTrue(torch.isfinite(hifi_nsf.m_source.l_linear.bias.grad).all())

        # Pure .half() inference without autocast must work cleanly.
        hifi_nsf_half = hifi_nsf.half().eval()
        with torch.no_grad():
            y_half = hifi_nsf_half(x.half(), f0.half(), g.half())
        self.assertEqual(y_half.dtype, torch.float16)
        self.assertTrue(torch.isfinite(y_half).all())

        hifi = HiFiGANGenerator(
            initial_channel=8,
            resblock_kernel_sizes=[3],
            resblock_dilation_sizes=[[1, 3]],
            upsample_rates=[4, 2],
            upsample_initial_channel=16,
            upsample_kernel_sizes=[8, 4],
            gin_channels=8,
        ).to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            y_hifi = hifi(x, g)
        self.assertEqual(y_hifi.dtype, torch.float32)
        self.assertTrue(torch.isfinite(y_hifi).all())

        refine = RefineGANGenerator(
            sample_rate=16000,
            downsample_rates=(2, 2, 2, 4),
            upsample_rates=(4, 2, 2, 2),
            num_mels=8,
        ).to(device)
        g_ref = torch.randn(1, 256, 1, device=device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            y_ref = refine(x, f0, g_ref)
        self.assertEqual(y_ref.dtype, torch.float32)
        self.assertTrue(torch.isfinite(y_ref).all())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for GradScaler tests")
    def test_independent_scalers_skip_detection_and_checkpoint_roundtrip(self):
        cfg = HParams(**json.loads(Path("rvc/configs/22000.json").read_text()))
        cfg.model.hidden_channels = cfg.model.inter_channels = 8
        cfg.model.filter_channels = 16
        cfg.model.upsample_initial_channel = 32
        cfg.model.n_layers = 1

        with tempfile.TemporaryDirectory() as tmp:
            args = parse_arguments([
                "--model-name", "fp16_scaler_test", "--sample-rate", "22000", "--gpus", "0",
                "--total-steps", "5", "--save-every-steps", "5", "--batch-size", "1",
            ])
            args.experiment_dir = Path(tmp)
            args.train_dtype = torch.float16
            trainer = Trainer(0, 1, args, cfg, torch.device("cuda:0"))
            trainer.build_models(None)

            self.assertIsNot(trainer.scaler_d, trainer.scaler_g)
            self.assertEqual(trainer.scaler_d.get_scale(), FP16_D_INIT_SCALE)
            self.assertEqual(trainer.scaler_g.get_scale(), FP16_G_INIT_SCALE)

            # Run a real scaled backward with an overflowing gradient on G and verify
            # finish_optimizer_step reports stepped=False without touching scaler_d.
            trainer.optim_g.zero_grad(set_to_none=True)
            first_param = next(trainer.net_g.parameters())
            overflow_loss = first_param.float().sum() * 1e38
            trainer.scaler_g.scale(overflow_loss).backward()
            _, g_stepped = trainer.finish_optimizer_step(
                trainer.optim_g,
                trainer.net_g,
                log_grad_norm=False,
                update_scaler=True,
                label="G",
                scaler=trainer.scaler_g,
            )
            self.assertFalse(g_stepped)
            self.assertEqual(trainer._skipped_steps["G"], 1)
            self.assertEqual(trainer.scaler_g.get_scale(), FP16_G_INIT_SCALE / 2.0)
            self.assertEqual(trainer.scaler_d.get_scale(), FP16_D_INIT_SCALE)

            # Initialize scaler_d via a clean finite step so state_dict has live scale.
            trainer.optim_d.zero_grad(set_to_none=True)
            d_param = next(trainer.net_d.parameters())
            trainer.scaler_d.scale(d_param.float().pow(2).mean()).backward()
            _, d_stepped = trainer.finish_optimizer_step(
                trainer.optim_d,
                trainer.net_d,
                log_grad_norm=False,
                update_scaler=True,
                label="D",
                scaler=trainer.scaler_d,
            )
            self.assertTrue(d_stepped)
            self.assertEqual(trainer._skipped_steps["D"], 0)

            # Round-trip both independent scalers through save_checkpoint / load_checkpoint.
            d_path = Path(tmp) / "D_1.pth"
            g_path = Path(tmp) / "G_1.pth"
            save_checkpoint(trainer.net_d, trainer.optim_d, 1e-4, 1, str(d_path), trainer.scaler_d)
            save_checkpoint(trainer.net_g, trainer.optim_g, 1e-4, 1, str(g_path), trainer.scaler_g)
            _, _, _, _, d_sd, _ = load_checkpoint(str(d_path), trainer.net_d, trainer.optim_d)
            _, _, _, _, g_sd, _ = load_checkpoint(str(g_path), trainer.net_g, trainer.optim_g)
            self.assertEqual(d_sd["scale"], FP16_D_INIT_SCALE)
            self.assertEqual(g_sd["scale"], FP16_G_INIT_SCALE / 2.0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for FP16 autocast tests")
    def test_discriminators_input_conv_fp32_under_fp16_autocast_and_half_inference(self):
        device = torch.device("cuda:0")
        torch.manual_seed(0)
        silence = torch.zeros(1, 1, 4096, device=device)

        # Disable cuDNN on GTX 16xx Turing GPUs (known cuDNN 9 FP16 grouped-conv bug).
        prev_cudnn = torch.backends.cudnn.enabled
        if "GTX16" in torch.cuda.get_device_name(device).upper().replace(" ", ""):
            torch.backends.cudnn.enabled = False
        try:
            for disc in (
                DiscriminatorS().to(device),
                DiscriminatorS(full_msd=True).to(device),
                DiscriminatorP(2).to(device),
                DiscriminatorR([512, 50, 240]).to(device),
            ):
                disc.train()
                disc.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out, fmap = disc(silence)
                self.assertEqual(fmap[0].dtype, torch.float32)
                if isinstance(disc, DiscriminatorS):
                    self.assertEqual(fmap[1].dtype, torch.float32)
                if isinstance(disc, DiscriminatorR):
                    self.assertEqual(out.dtype, torch.float32)
                    self.assertTrue(all(f.dtype == torch.float32 for f in fmap))

                # Large coherent gradient (> FP16 max 65504 after spatial reduction) must
                # stay finite on convs[0].bias (and convs[1].bias on MSD/MRD).
                target_idx = 1 if isinstance(disc, (DiscriminatorS, DiscriminatorR)) else 0
                grad_out = torch.full_like(fmap[target_idx], 100.0)
                fmap[target_idx].backward(grad_out)
                self.assertTrue(torch.isfinite(disc.convs[0].bias.grad).all())
                self.assertTrue(torch.isfinite(disc.convs[target_idx].bias.grad).all())
                self.assertGreater(disc.convs[target_idx].bias.grad.abs().max().item(), 65504.0)

                # Pure .half() eval without autocast must also succeed.
                disc_half = disc.half().eval()
                with torch.no_grad():
                    out_half, _ = disc_half(silence.half())
                self.assertEqual(out_half.dtype, torch.float16)
                self.assertTrue(torch.isfinite(out_half).all())
        finally:
            torch.backends.cudnn.enabled = prev_cudnn

    def test_discriminators_fp32_guard_under_cpu_autocast(self):
        torch.manual_seed(0)
        silence = torch.zeros(1, 1, 4096)

        for disc in (
            DiscriminatorS(),
            DiscriminatorS(full_msd=True),
            DiscriminatorR([512, 50, 240]),
        ):
            disc.train()
            disc.zero_grad(set_to_none=True)
            with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                out, fmap = disc(silence)
            self.assertEqual(fmap[0].dtype, torch.float32)
            self.assertEqual(fmap[1].dtype, torch.float32)
            if isinstance(disc, DiscriminatorS):
                # Deeper MSD convs still participate in autocast.
                self.assertEqual(fmap[2].dtype, torch.bfloat16)
            else:
                # Full MRD branch stays in FP32.
                self.assertEqual(out.dtype, torch.float32)
                self.assertTrue(all(f.dtype == torch.float32 for f in fmap))

            out.float().mean().backward()
            self.assertTrue(torch.isfinite(disc.convs[0].bias.grad).all())
            self.assertTrue(torch.isfinite(disc.convs[1].bias.grad).all())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for FP16 resume tests")
    def test_fp16_resume_scaler_validation_floor_and_reset_optimizer(self):
        cfg = HParams(**json.loads(Path("rvc/configs/22000.json").read_text()))
        cfg.model.hidden_channels = cfg.model.inter_channels = 8
        cfg.model.filter_channels = 16
        cfg.model.upsample_initial_channel = 32
        cfg.model.n_layers = 1

        def build_trainer(tmp_dir, extra_args=()):
            args = parse_arguments([
                "--model-name", "fp16_resume", "--sample-rate", "22000", "--gpus", "0",
                "--total-steps", "20", "--save-every-steps", "10", "--batch-size", "1",
                *extra_args,
            ])
            args.experiment_dir = str(tmp_dir)
            args.train_dtype = torch.float16
            trainer = Trainer(0, 1, args, cfg, torch.device("cuda:0"))
            trainer.sampler = [0] * 10
            trainer.build_models(None)
            return trainer

        with tempfile.TemporaryDirectory() as tmp:
            t0 = build_trainer(tmp)
            d_path = Path(tmp) / "D_10.pth"
            g_path = Path(tmp) / "G_10.pth"
            save_checkpoint(t0.net_d, t0.optim_d, 1e-4, 1, str(d_path), t0.scaler_d, {"step": 10})
            save_checkpoint(t0.net_g, t0.optim_g, 1e-4, 1, str(g_path), t0.scaler_g, {"step": 10, "epoch_step": 0})

            def rewrite_scalers(d_scaler, g_scaler):
                d_raw = torch.load(d_path, map_location="cpu", weights_only=True)
                g_raw = torch.load(g_path, map_location="cpu", weights_only=True)
                d_raw["scaler"] = d_scaler
                g_raw["scaler"] = g_scaler
                torch.save(d_raw, d_path)
                torch.save(g_raw, g_path)

            base_sd = {
                "growth_factor": 2.0,
                "backoff_factor": 0.5,
                "growth_interval": 2000,
                "_growth_tracker": 5,
            }

            # 1. Independent valid scalers restore cleanly.
            rewrite_scalers(dict(base_sd, scale=32.0), dict(base_sd, scale=128.0))
            t1 = build_trainer(tmp)
            t1.restore(str(g_path), str(d_path))
            self.assertEqual(t1.scaler_d.get_scale(), 32.0)
            self.assertEqual(t1.scaler_g.get_scale(), 128.0)

            # 2. Legacy D-only scaler falls back cleanly to G.
            rewrite_scalers(dict(base_sd, scale=64.0), {})
            t2 = build_trainer(tmp)
            t2.restore(str(g_path), str(d_path))
            self.assertEqual(t2.scaler_d.get_scale(), 64.0)
            self.assertEqual(t2.scaler_g.get_scale(), 64.0)

            # 3. Corrupted zero / NaN scalers are rejected instead of turning weights into NaN.
            rewrite_scalers(dict(base_sd, scale=0.0), dict(base_sd, scale=float("nan")))
            t3 = build_trainer(tmp)
            t3.restore(str(g_path), str(d_path))
            self.assertEqual(t3.scaler_d.get_scale(), FP16_D_INIT_SCALE)
            self.assertEqual(t3.scaler_g.get_scale(), FP16_G_INIT_SCALE)
            t3.optim_d.zero_grad(set_to_none=True)
            d_param = next(t3.net_d.parameters())
            t3.scaler_d.scale(d_param.float().pow(2).mean()).backward()
            _, d_stepped = t3.finish_optimizer_step(
                t3.optim_d, t3.net_d, False, True, label="D", scaler=t3.scaler_d
            )
            self.assertTrue(d_stepped)
            self.assertTrue(torch.isfinite(d_param).all())

            # 4. Tiny positive scale is clamped to FP16_MIN_SCALE, and --reset-optimizer resets scalers.
            rewrite_scalers(dict(base_sd, scale=0.25), dict(base_sd, scale=65536.0))
            t4 = build_trainer(tmp)
            t4.restore(str(g_path), str(d_path))
            self.assertEqual(t4.scaler_d.get_scale(), FP16_MIN_SCALE)
            self.assertEqual(t4.scaler_g.get_scale(), FP16_MAX_SCALE)

            t5 = build_trainer(tmp, extra_args=("--reset-optimizer",))
            t5.restore(str(g_path), str(d_path))
            self.assertEqual(t5.scaler_d.get_scale(), FP16_D_INIT_SCALE)
            self.assertEqual(t5.scaler_g.get_scale(), FP16_G_INIT_SCALE)

            # 5. Overflow at FP16_MIN_SCALE still reports stepped=False and floors scale at FP16_MIN_SCALE.
            t4.optim_d.zero_grad(set_to_none=True)
            p = next(t4.net_d.parameters())
            t4.scaler_d.scale(p.float().sum() * 1e39).backward()
            _, stepped = t4.finish_optimizer_step(
                t4.optim_d, t4.net_d, False, True, label="D", scaler=t4.scaler_d
            )
            self.assertFalse(stepped)
            self.assertEqual(t4.scaler_d.get_scale(), FP16_MIN_SCALE)
            self.assertTrue(torch.isfinite(p).all())

    def test_record_losses_ignores_nonfinite_steps_without_poisoning_window(self):
        cfg = HParams(**json.loads(Path("rvc/configs/22000.json").read_text()))
        cfg.model.hidden_channels = cfg.model.inter_channels = 8
        cfg.model.filter_channels = 16
        cfg.model.upsample_initial_channel = 32
        cfg.model.n_layers = 1

        class _DummyWriter:
            def __init__(self):
                self.scalars = {}

            def add_scalar(self, key, value, step):
                self.scalars[key] = value

        class _DummyProgress:
            def set_postfix_str(self, *_args, **_kwargs):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            args = parse_arguments([
                "--model-name", "loss_guard", "--sample-rate", "22000", "--gpus", "0",
                "--total-steps", "5", "--save-every-steps", "5", "--batch-size", "1",
            ])
            args.experiment_dir = tmp
            args.train_dtype = torch.float32
            trainer = Trainer(0, 1, args, cfg, torch.device("cpu"))
            trainer.build_models(None)
            trainer.log_interval = 3
            trainer.writer = _DummyWriter()
            trainer.progress = _DummyProgress()

            # 2 finite steps + 1 non-finite overflow step -> average of the 2 finite steps.
            for step, vec in enumerate(
                (
                    torch.tensor([10.0, 2.0, 1.0, 3.0, 4.0, 2.0]),
                    torch.tensor([float("nan"), float("inf"), 1.0, 3.0, 4.0, 2.0]),
                    torch.tensor([20.0, 4.0, 3.0, 5.0, 6.0, 4.0]),
                ),
                start=1,
            ):
                trainer.global_step = step
                trainer.record_losses(vec, (1.0, 2.0))

            self.assertAlmostEqual(trainer.writer.scalars["loss/g/total"], 15.0, places=5)
            self.assertAlmostEqual(trainer.writer.scalars["loss/d/adv"], 3.0, places=5)
            self.assertAlmostEqual(trainer.writer.scalars["loss/g/mel"], 5.0, places=5)
            self.assertEqual(trainer.logged_losses, (15.0, 3.0, 5.0))

            # All-non-finite window must not produce 0/0 NaN losses.
            trainer.writer.scalars.clear()
            for step in (4, 5, 6):
                trainer.global_step = step
                trainer.record_losses(
                    torch.tensor([float("nan")] * 6), (float("inf"), float("inf"))
                )
            self.assertNotIn("loss/g/total", trainer.writer.scalars)
            self.assertEqual(trainer.batch_count.item(), 0.0)


if __name__ == "__main__":
    unittest.main()
