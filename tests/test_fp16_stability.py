import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from rvc.algorithm.attentions import MultiHeadAttention
from rvc.algorithm.generators.hifigan import HiFiGANGenerator
from rvc.algorithm.generators.hifigan_nsf import HiFiGANNSFGenerator
from rvc.algorithm.generators.refinegan import RefineGANGenerator
from rvc.train.train import (
    FP16_D_INIT_SCALE,
    FP16_G_INIT_SCALE,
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
                "--model-name", "fp16_ddp", "--sample-rate", "40000",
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
        cfg = HParams(**json.loads(Path("rvc/configs/40000.json").read_text()))
        cfg.model.hidden_channels = cfg.model.inter_channels = 8
        cfg.model.filter_channels = 16
        cfg.model.upsample_initial_channel = 32
        cfg.model.n_layers = 1

        with tempfile.TemporaryDirectory() as tmp:
            args = parse_arguments([
                "--model-name", "fp16_scaler_test", "--sample-rate", "40000", "--gpus", "0",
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


if __name__ == "__main__":
    unittest.main()
