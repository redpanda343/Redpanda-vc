import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from click.testing import CliRunner

from rvc.algorithm.discriminators import (
    MRD_32K_BANDS,
    DiscriminatorR,
    MultiPeriodDiscriminator,
    PQMFDownsampler,
)
from rvc.algorithm.synthesizers import Synthesizer
from rvc.train.losses import discriminator_loss, feature_loss, generator_loss
from rvc.train.process.extract_model import extract_model
from rvc.train.train import (
    CONVERT_PRETRAIN_RESET_PREFIXES,
    DISC_JITTER_SHIFT,
    Trainer,
    discriminator_checkpoint_info,
    jitter_discriminator_pair,
    msd0_r1_penalty,
    parse_arguments,
)
from rvc.train.utils import HParams, replace_keys_in_dict, save_checkpoint


def _tiny_config(sr: int) -> HParams:
    raw = json.loads(Path(f"rvc/configs/{sr}.json").read_text(encoding="utf-8"))
    raw["model"].update(
        inter_channels=8,
        hidden_channels=8,
        filter_channels=16,
        text_enc_hidden_dim=8,
        n_heads=2,
        n_layers=1,
        upsample_initial_channel=32,
        resblock_kernel_sizes=[3],
        resblock_dilation_sizes=[[1, 3, 5]],
        gin_channels=8,
        spk_embed_dim=4,
    )
    return HParams(**raw)


class ConvertPretrainTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)

    def test_discriminator_r_resolutions_for_32k_and_22k(self):
        disc_32 = MultiPeriodDiscriminator(
            version="v3", full_msd=True, sample_rate=32000
        )
        mrd_32 = [d for d in disc_32.discriminators if isinstance(d, DiscriminatorR)]
        self.assertEqual(
            [d.resolution for d in mrd_32],
            [[1024, 160, 800], [2048, 320, 1600], [512, 64, 320]],
        )
        for branch in mrd_32:
            self.assertTrue(branch.use_hann_window)
            self.assertTrue(branch.normalized_stft)
            self.assertEqual(branch.bands, MRD_32K_BANDS)
            self.assertIsNone(branch.convs)
            self.assertEqual(len(branch.band_convs), len(MRD_32K_BANDS))
            n_bins = branch.resolution[0] // 2 + 1
            self.assertEqual(branch.band_slices[0][0], 0)
            self.assertEqual(branch.band_slices[-1][1], n_bins)
            self.assertEqual(
                sum(hi - lo for lo, hi in branch.band_slices), n_bins
            )

        disc_22 = MultiPeriodDiscriminator(
            version="v3", full_msd=True, sample_rate=22000
        )
        mrd_22 = [d for d in disc_22.discriminators if isinstance(d, DiscriminatorR)]
        self.assertEqual(
            [d.resolution for d in mrd_22],
            [[1024, 120, 600], [2048, 220, 1100], [512, 50, 240]],
        )
        for branch in mrd_22:
            self.assertFalse(branch.use_hann_window)
            self.assertFalse(branch.normalized_stft)
            self.assertIsNone(branch.band_convs)
            self.assertIsNotNone(branch.convs)

        # Verify 32 kHz full_msd uses PQMF anti-aliasing scales while 22 kHz keeps AvgPool1d.
        self.assertTrue(disc_32.use_pqmf_scales)
        self.assertIsNone(disc_32.scale_pool)
        self.assertEqual(len(disc_32.pqmf_scales), 2)
        self.assertIsInstance(disc_32.pqmf_scales[0], PQMFDownsampler)
        self.assertIsInstance(disc_32.pqmf_scales[1], PQMFDownsampler)
        self.assertFalse(disc_22.use_pqmf_scales)
        self.assertIsNotNone(disc_22.scale_pool)
        self.assertIsNone(disc_22.pqmf_scales)

        # Verify PQMF stops Nyquist-region tones while preserving low-band energy.
        t = torch.arange(12800, dtype=torch.float32).view(1, 1, -1)
        lo_tone = torch.sin(2.0 * torch.pi * 0.05 * t)
        hi_tone = torch.sin(2.0 * torch.pi * 0.45 * t)
        pqmf_2 = disc_32.pqmf_scales[0]
        self.assertGreater(pqmf_2(lo_tone)[..., 200:-200].pow(2).mean().sqrt().item(), 0.65)
        self.assertLess(pqmf_2(hi_tone)[..., 200:-200].pow(2).mean().sqrt().item(), 1e-4)

        # Verify checkpoint metadata detection recognizes multi-band 32 kHz v3 D.
        with tempfile.TemporaryDirectory() as tmp:
            d32_path = Path(tmp) / "D_32k.pth"
            torch.save({"model": disc_32.state_dict()}, d32_path)
            info = discriminator_checkpoint_info(str(d32_path))
            self.assertIsNotNone(info)
            self.assertEqual(info.version, "v3")
            self.assertTrue(info.full_msd)

        # Verify forward & backward on 32 kHz 0.4s segment_size (12800 samples)
        # both without intermediates (11 outputs) and with CoMBD intermediates (13 outputs).
        real = torch.randn(1, 1, 12800)
        fake = torch.randn_like(real, requires_grad=True)
        real_s, fake_s, real_m, fake_m = disc_32(real, fake)
        self.assertEqual(len(real_s), 11)
        self.assertEqual(len(fake_s), 11)
        for fmap_r in real_m[-3:]:
            self.assertEqual(len(fmap_r), 6)

        y_f2 = torch.randn(1, 1, 6400, requires_grad=True)
        y_f4 = torch.randn(1, 1, 3200, requires_grad=True)
        real_c, fake_c, real_mc, fake_mc = disc_32(
            real, fake, y_hat_intermediates=(y_f2, y_f4)
        )
        self.assertEqual(len(real_c), 13)
        self.assertEqual(len(fake_c), 13)
        loss = (
            generator_loss(fake_c)[0]
            + feature_loss(real_mc, fake_mc)
            + discriminator_loss(real_c, fake_c, return_details=False)[0]
        )
        loss.backward()
        self.assertTrue(fake.grad.isfinite().all())
        self.assertGreater(fake.grad.norm().item(), 0.0)
        self.assertTrue(y_f2.grad.isfinite().all())
        self.assertGreater(y_f2.grad.norm().item(), 0.0)
        self.assertTrue(y_f4.grad.isfinite().all())
        self.assertGreater(y_f4.grad.norm().item(), 0.0)
        for branch in mrd_32:
            self.assertIsNotNone(branch.conv_post.bias.grad)
            self.assertTrue(branch.conv_post.bias.grad.isfinite().all())
            for stack in branch.band_convs:
                self.assertIsNotNone(stack[0].bias.grad)
                self.assertTrue(stack[0].bias.grad.isfinite().all())

        # Verify R1 penalty works cleanly with PQMF scales.
        r1 = msd0_r1_penalty(disc_32, real)
        self.assertIsNotNone(r1)
        self.assertTrue(torch.isfinite(r1))

        # Verify DC invariance on 32 kHz Multi-Band DiscriminatorR.
        dc = torch.tensor([[[0.07]]])
        mrd0 = mrd_32[0].eval()
        base_mrd, base_fmaps = mrd0(real)
        shifted_mrd, shifted_fmaps = mrd0(real + dc)
        torch.testing.assert_close(shifted_mrd, base_mrd, atol=1e-5, rtol=1e-5)
        for a, b in zip(shifted_fmaps, base_fmaps, strict=True):
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
        mrd0.train()

        # Verify stride-4 aligned jitter and sub-4 full_rate_shift for CoMBD.
        gen = torch.Generator(device="cpu").manual_seed(7)
        w_j, f_j, (j_f2, j_f4) = jitter_discriminator_pair(
            real,
            fake.detach(),
            max_shift=DISC_JITTER_SHIFT,
            generator=gen,
            intermediates=(y_f2.detach(), y_f4.detach()),
        )
        self.assertEqual(w_j.size(-1), 12800 - DISC_JITTER_SHIFT)
        self.assertEqual(f_j.size(-1), 12800 - DISC_JITTER_SHIFT)
        self.assertEqual(j_f2.size(-1), (12800 - DISC_JITTER_SHIFT) // 2)
        self.assertEqual(j_f4.size(-1), (12800 - DISC_JITTER_SHIFT) // 4)
        real_sh, fake_sh, _, _ = disc_32(
            w_j, f_j, y_hat_intermediates=(j_f2, j_f4), full_rate_shift=3
        )
        self.assertEqual(len(real_sh), 13)
        self.assertEqual(len(fake_sh), 13)

    def test_convert_pretrain_loads_finetuneable_and_resets_specified_modules(self):
        cfg22 = _tiny_config(22000)
        cfg22.model.spk_embed_dim = 6
        torch.manual_seed(10)
        net22 = Synthesizer(
            cfg22.data.filter_length // 2 + 1,
            cfg22.train.segment_size // cfg22.data.hop_length,
            **cfg22.model,
            use_f0=True,
            sr=22000,
            vocoder="HiFi-GAN",
        )
        # Keep net22's well-conditioned random weights (seeded differently from net32).
        # Give enc_q.pre, emb_g, and trained flow.post distinct non-zero offsets.
        with torch.no_grad():
            net22.enc_q.pre.weight.add_(1.5)
            net22.emb_g.weight.add_(3.0)
            net22.enc_p.emb_phone.weight.add_(0.05)
            net22.flow.flows[0].post.weight.normal_(0.0, 0.05)

        opt22 = torch.optim.AdamW(net22.parameters(), lr=1e-4)
        scaler22 = torch.amp.GradScaler(enabled=False)

        for target_speakers in (1, 5):
            with self.subTest(target_speakers=target_speakers), tempfile.TemporaryDirectory() as tmp:
                pretrain_g = Path(tmp) / "f0G22k.pth"
                pretrain_d = Path(tmp) / "f0D22k.pth"
                save_checkpoint(net22, opt22, 1e-4, 38, str(pretrain_g), scaler22, extra={"step": 231000})

                # Also create a 22k D checkpoint to ensure convert_pretrain ignores it.
                disc22 = MultiPeriodDiscriminator(version="v3", full_msd=True, sample_rate=22000)
                with torch.no_grad():
                    for p in disc22.parameters():
                        p.fill_(0.77)
                save_checkpoint(
                    disc22,
                    torch.optim.AdamW(disc22.parameters(), lr=1e-4),
                    1e-4,
                    41,
                    str(pretrain_d),
                    scaler22,
                    extra={"step": 245000},
                )

                exp_dir = Path(tmp) / "exp32k"
                exp_dir.mkdir()
                (exp_dir / "model_info.json").write_text(
                    json.dumps({"speakers_id": target_speakers}), encoding="utf-8"
                )

                cfg32 = _tiny_config(32000)
                args = parse_arguments(
                    [
                        "--model-name",
                        "exp32k",
                        "--sample-rate",
                        "32000",
                        "--gpus",
                        "0",
                        "--total-steps",
                        "10",
                        "--save-every-steps",
                        "5",
                        "--batch-size",
                        "1",
                        "--pretrained-g",
                        str(pretrain_g),
                        "--pretrained-d",
                        str(pretrain_d),
                        "--convert-pretrain",
                        "--v3-discriminator",
                        "--full-msd",
                        "--multiscale-mel-loss",
                    ]
                )
                self.assertEqual(args.pretrained_d, "")
                args.experiment_dir = str(exp_dir)

                torch.manual_seed(99)
                trainer = Trainer(0, 1, args, cfg32, torch.device("cpu"))
                trainer.build_models(None, None)

                # Snapshot fresh 32k weights before restore.
                fresh_g = {k: v.detach().clone() for k, v in trainer.net_g.state_dict().items()}
                fresh_d = {k: v.detach().clone() for k, v in trainer.net_d.state_dict().items()}

                # Verify 32k MRD resolutions were instantiated on net_d.
                mrd = [
                    d
                    for d in trainer.net_d.discriminators
                    if isinstance(d, DiscriminatorR)
                ]
                self.assertEqual(
                    [d.resolution for d in mrd],
                    [[1024, 160, 800], [2048, 320, 1600], [512, 64, 320]],
                )
                # Verify fresh dec m_source gain seed (-0.8).
                self.assertAlmostEqual(
                    trainer.net_g.dec.m_source.l_linear.weight.item(), -0.8, places=5
                )

                epoch, start_batch, extra = trainer.restore(None, None)
                self.assertEqual((epoch, start_batch, extra), (1, 0, {}))

                # Optimizers & GradScalers must be completely fresh.
                self.assertEqual(len(trainer.optim_g.state), 0)
                self.assertEqual(len(trainer.optim_d.state), 0)

                # Discriminator must stay freshly initialized (never loaded from 22k D).
                for k, v in trainer.net_d.state_dict().items():
                    self.assertTrue(torch.equal(v, fresh_d[k]), f"D tensor changed: {k}")

                # Every parameter in G must remain finetuneable.
                for name, p in trainer.net_g.named_parameters():
                    self.assertTrue(p.requires_grad, f"Parameter frozen: {name}")

                # Check every G tensor: reset prefixes stay fresh, all others match 22k ckpt.
                saved_norm = replace_keys_in_dict(
                    replace_keys_in_dict(
                        torch.load(pretrain_g, map_location="cpu", weights_only=True)["model"],
                        ".weight_v",
                        ".parametrizations.weight.original1",
                    ),
                    ".weight_g",
                    ".parametrizations.weight.original0",
                )
                after_g = trainer.net_g.state_dict()
                loaded_keys, reset_keys = [], []
                for k, v in after_g.items():
                    if k.startswith(CONVERT_PRETRAIN_RESET_PREFIXES):
                        reset_keys.append(k)
                        self.assertTrue(
                            torch.equal(v, fresh_g[k]),
                            f"Reset tensor {k} was unexpectedly overwritten",
                        )
                    else:
                        loaded_keys.append(k)
                        self.assertTrue(
                            torch.equal(v, saved_norm[k]),
                            f"Finetuneable tensor {k} was not loaded from 22k pretrain",
                        )

                self.assertTrue(any(k.startswith("enc_p.") for k in loaded_keys))
                self.assertTrue(any(k.startswith("flow.") for k in loaded_keys))
                self.assertTrue(any(k.startswith("enc_q.enc.") for k in loaded_keys))
                self.assertTrue(any(k.startswith("enc_q.proj.") for k in loaded_keys))
                self.assertTrue(any(k.startswith("enc_q.pre.") for k in reset_keys))
                self.assertTrue(any(k.startswith("dec.") for k in reset_keys))
                self.assertIn("emb_g.weight", reset_keys)

                # Verify CoMBD projections are active for 32 kHz full_msd HiFi-GAN
                # and stripped cleanly when exporting inference checkpoints.
                self.assertTrue(trainer.use_combd)
                self.assertTrue(trainer.net_g.combd_projections)
                self.assertEqual(len(trainer.net_g.dec.combd_projs), 2)
                export_path = exp_dir / "exported_32k.pth"
                extract_model(
                    ckpt=trainer.net_g.state_dict(),
                    sr=32000,
                    name="exp32k",
                    model_path=str(export_path),
                    epoch=1,
                    step=0,
                    hps=cfg32,
                    vocoder="HiFi-GAN",
                    version="v2",
                    export_dtype=torch.float32,
                    verbose=False,
                )
                exported_weights = torch.load(
                    export_path, map_location="cpu", weights_only=True
                )["weight"]
                self.assertFalse(
                    any("combd_projs" in k for k in exported_weights),
                    "Training-only combd_projs leaked into exported inference weights",
                )
                self.assertFalse(
                    any("enc_q" in k for k in exported_weights),
                    "Training-only enc_q leaked into exported inference weights",
                )

                # Verify a full 32k forward + CoMBD intermediates + backward passes
                # gradients into loaded parts, reset parts, and both CoMBD projections.
                frames = 45
                phone = torch.randn(1, frames, cfg32.model.text_enc_hidden_dim)
                lengths = torch.tensor([frames], dtype=torch.long)
                pitch = torch.full((1, frames), 100, dtype=torch.long)
                pitchf = torch.full((1, frames), 200.0)
                spec = torch.randn(1, cfg32.data.filter_length // 2 + 1, frames)
                sid = torch.tensor([0], dtype=torch.long)
                audio, _, _, _, (_, z_p, m_p, logs_p, _, logs_q), (y_f2, y_f4) = (
                    trainer.net_g(
                        phone,
                        lengths,
                        pitch,
                        pitchf,
                        spec,
                        lengths,
                        sid,
                        return_intermediates=True,
                    )
                )
                self.assertEqual(audio.shape, (1, 1, cfg32.train.segment_size))
                self.assertEqual(y_f2.shape, (1, 1, cfg32.train.segment_size // 2))
                self.assertEqual(y_f4.shape, (1, 1, cfg32.train.segment_size // 4))
                loss = (
                    audio.square().mean()
                    + y_f2.square().mean()
                    + y_f4.square().mean()
                    + (z_p - m_p).square().mean()
                    + logs_p.square().mean()
                    + logs_q.square().mean()
                )
                loss.backward()
                self.assertTrue(trainer.net_g.enc_p.emb_phone.weight.grad.isfinite().all())
                self.assertGreater(trainer.net_g.enc_p.emb_phone.weight.grad.norm().item(), 0.0)
                self.assertGreater(trainer.net_g.flow.flows[0].pre.weight.grad.norm().item(), 0.0)
                self.assertGreater(trainer.net_g.enc_q.pre.weight.grad.norm().item(), 0.0)
                self.assertGreater(trainer.net_g.dec.ups[0].bias.grad.norm().item(), 0.0)
                self.assertGreater(trainer.net_g.dec.combd_projs[0].weight.grad.norm().item(), 0.0)
                self.assertGreater(trainer.net_g.dec.combd_projs[1].weight.grad.norm().item(), 0.0)
                self.assertGreater(trainer.net_g.emb_g.weight.grad.norm().item(), 0.0)

                # Step both optimizers (using CoMBD intermediates), save 32k checkpoints,
                # and verify resume does NOT re-convert.
                trainer.optim_g.step()
                real_wave = torch.randn(1, 1, cfg32.train.segment_size)
                real_s, fake_s, _, _ = trainer.net_d(
                    real_wave,
                    audio.detach(),
                    y_hat_intermediates=(y_f2.detach(), y_f4.detach()),
                )
                self.assertEqual(len(real_s), 13)
                d_loss = discriminator_loss(real_s, fake_s, return_details=False)[0]
                d_loss.backward()
                trainer.optim_d.step()

                g_ckpt = str(exp_dir / "G_5.pth")
                d_ckpt = str(exp_dir / "D_5.pth")
                save_checkpoint(
                    trainer.net_g, trainer.optim_g, 1e-4, 1, g_ckpt, trainer.scaler_g,
                    extra={"step": 5, "epoch_step": 0},
                )
                save_checkpoint(
                    trainer.net_d, trainer.optim_d, 1e-4, 1, d_ckpt, trainer.scaler_d,
                    extra={"step": 5},
                )
                saved_dec = trainer.net_g.dec.ups[0].bias.detach().clone()
                saved_pre = trainer.net_g.enc_q.pre.weight.detach().clone()
                saved_emb = trainer.net_g.emb_g.weight.detach().clone()
                saved_d = trainer.net_d.discriminators[0].conv_post.bias.detach().clone()

                resumed = Trainer(0, 1, args, _tiny_config(32000), torch.device("cpu"))
                resumed.sampler = [None] * 10
                resumed.build_models(g_ckpt, d_ckpt)
                resumed.restore(g_ckpt, d_ckpt)
                self.assertTrue(torch.equal(resumed.net_g.dec.ups[0].bias, saved_dec))
                self.assertTrue(torch.equal(resumed.net_g.enc_q.pre.weight, saved_pre))
                self.assertTrue(torch.equal(resumed.net_g.emb_g.weight, saved_emb))
                self.assertTrue(
                    torch.equal(resumed.net_d.discriminators[0].conv_post.bias, saved_d)
                )
                self.assertGreater(len(resumed.optim_g.state), 0)
                self.assertGreater(len(resumed.optim_d.state), 0)

    def test_convert_pretrain_real_f0g22k_if_available(self):
        f0g22 = Path("models/pretraineds/hifi-gan/f0G22k.pth")
        if not f0g22.is_file():
            self.skipTest("f0G22k.pth not present")
        cfg32 = HParams(**json.loads(Path("rvc/configs/32000.json").read_text(encoding="utf-8")))
        net32 = Synthesizer(
            cfg32.data.filter_length // 2 + 1,
            cfg32.train.segment_size // cfg32.data.hop_length,
            **cfg32.model,
            use_f0=True,
            sr=32000,
            vocoder="HiFi-GAN",
        )
        fresh_dec = net32.dec.conv_pre.weight.detach().clone()
        fresh_pre = net32.enc_q.pre.weight.detach().clone()
        fresh_emb = net32.emb_g.weight.detach().clone()
        trainer = Trainer.__new__(Trainer)
        trainer.rank = 0
        trainer.load_pretrained(
            net32, str(f0g22), "G", match_speakers=True, convert_pretrain=True
        )
        self.assertTrue(torch.equal(net32.dec.conv_pre.weight, fresh_dec))
        self.assertTrue(torch.equal(net32.enc_q.pre.weight, fresh_pre))
        self.assertTrue(torch.equal(net32.emb_g.weight, fresh_emb))
        saved_g22 = torch.load(f0g22, map_location="cpu", weights_only=True)["model"]
        self.assertTrue(
            torch.equal(net32.enc_p.emb_phone.weight, saved_g22["enc_p.emb_phone.weight"])
        )

    def test_pretrained_selector_convert_pretrain(self):
        from shared.tools.pretrained_selector import pretrained_selector

        with patch(
            "shared.tools.prerequisites_download.ensure_hifigan_22k_pretrained",
            return_value=("models/pretraineds/hifi-gan/f0G22k.pth", "models/pretraineds/hifi-gan/f0D22k.pth"),
        ):
            g_path, d_path = pretrained_selector(
                "HiFi-GAN", 32000, "v2", convert_pretrain=True
            )
        self.assertEqual(g_path, "models/pretraineds/hifi-gan/f0G22k.pth")
        self.assertEqual(d_path, "")

    def test_cli_and_webui_convert_pretrain(self):
        import core
        import gradio as gr
        from tabs.train.rvc import rvc_train_tab

        with patch("core.subprocess.run") as run:
            run.return_value.returncode = 0
            result = CliRunner().invoke(
                core.cli,
                [
                    "train",
                    "--model-name",
                    "conv_32k",
                    "--sample-rate",
                    "32000",
                    "--convert-pretrain",
                    "--v3-discriminator",
                    "--full-msd",
                    "--multiscale-mel-loss",
                ],
            )
            self.assertEqual(result.exit_code, 0, result.output)
            args = parse_arguments(run.call_args.args[0][2:])
            self.assertEqual(args.sample_rate, 32000)
            self.assertTrue(args.convert_pretrain)
            self.assertTrue(args.default_pretrained)
            self.assertEqual(args.pretrained_d, "")

        # Custom pretrained with convert_pretrain strips --pretrained-d.
        with patch("core.subprocess.run") as run:
            run.return_value.returncode = 0
            result = CliRunner().invoke(
                core.cli,
                [
                    "train",
                    "--model-name",
                    "conv_32k_custom",
                    "--sample-rate",
                    "32000",
                    "--custom-pretrained",
                    "--g-pretrained-path",
                    "models/pretraineds/hifi-gan/f0G22k.pth",
                    "--d-pretrained-path",
                    "models/pretraineds/hifi-gan/f0D22k.pth",
                    "--convert-pretrain",
                ],
            )
            self.assertEqual(result.exit_code, 0, result.output)
            cmd = run.call_args.args[0]
            self.assertIn("--convert-pretrain", cmd)
            self.assertNotIn("--pretrained-d", cmd)

        # Invalid combinations fail cleanly.
        with self.assertRaisesRegex(ValueError, "Pretrained"):
            core._build_train_command(
                "m", True, True, 10, 32000, 1, "0", False, False, convert_pretrain=True
            )
        with self.assertRaisesRegex(ValueError, "HiFi-GAN"):
            core._build_train_command(
                "m", True, True, 10, 32000, 1, "0", True, False,
                vocoder="RefineGAN", convert_pretrain=True,
            )

        # WebUI check: Sampling Rate includes 32000 and Convert Pretrain is wired.
        with gr.Blocks(analytics_enabled=False) as ui:
            rvc_train_tab()
        callback = next(fn for fn in ui.fns.values() if fn.name == "start_training")
        by_label = {c.label: c for c in callback.inputs}
        self.assertIn("Convert Pretrain", by_label)
        self.assertFalse(by_label["Convert Pretrain"].value)
        sr_choices = [
            ch[1] if isinstance(ch, tuple) else ch
            for ch in by_label["Sampling Rate"].choices
        ]
        self.assertEqual(sr_choices, ["22000", "32000"])

        values = {c.label: c.value for c in callback.inputs}
        values.update(
            {
                "GPU Number": "0",
                "Sampling Rate": "32000",
                "Pretrained": True,
                "Convert Pretrain": True,
                "V3 Discriminator": True,
                "Full HiFi-GAN MSD": True,
                "Multi-Scale Mel Loss": True,
            }
        )
        with patch("core.start_training", return_value="Started") as start:
            callback.fn(*(values[c.label] for c in callback.inputs))
        args = parse_arguments(start.call_args.args[0][2:])
        self.assertEqual(args.sample_rate, 32000)
        self.assertTrue(args.convert_pretrain)
        self.assertTrue(args.v3_discriminator)
        self.assertTrue(args.full_msd)
        self.assertTrue(args.multiscale_mel_loss)
        self.assertEqual(args.pretrained_d, "")


if __name__ == "__main__":
    unittest.main()
