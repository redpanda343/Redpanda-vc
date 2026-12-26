import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from click.testing import CliRunner

from rvc.algorithm.discriminators import (
    MRD_32K_BANDS,
    MRD_32K_LOG1P_RESOLUTIONS,
    MRD_32K_LOG1P_SCALE,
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
    LOG1P_MRD_G_WARMUP_STEPS,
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
        self.assertEqual(disc_32.num_log1p_mrd, len(MRD_32K_LOG1P_RESOLUTIONS))
        self.assertEqual(
            [d.resolution for d in mrd_32],
            [
                [1024, 160, 800],
                [2048, 320, 1600],
                [512, 64, 320],
                *MRD_32K_LOG1P_RESOLUTIONS,
            ],
        )
        self.assertEqual(
            [d.log1p_scale for d in mrd_32],
            [0.0, 0.0, 0.0, MRD_32K_LOG1P_SCALE, MRD_32K_LOG1P_SCALE],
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
        self.assertEqual(disc_22.num_log1p_mrd, 0)
        mrd_22 = [d for d in disc_22.discriminators if isinstance(d, DiscriminatorR)]
        self.assertEqual(
            [d.resolution for d in mrd_22],
            [[1024, 120, 600], [2048, 220, 1100], [512, 50, 240]],
        )
        for branch in mrd_22:
            self.assertFalse(branch.use_hann_window)
            self.assertFalse(branch.normalized_stft)
            self.assertEqual(branch.log1p_scale, 0.0)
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
        self.assertLess(pqmf_2(hi_tone)[..., 200:-200].pow(2).mean().sqrt().item(), 1e-3)

        # Verify checkpoint metadata detection recognizes multi-band 32 kHz v3 D.
        with tempfile.TemporaryDirectory() as tmp:
            d32_path = Path(tmp) / "D_32k.pth"
            torch.save({"model": disc_32.state_dict()}, d32_path)
            info = discriminator_checkpoint_info(str(d32_path))
            self.assertIsNotNone(info)
            self.assertEqual(info.version, "v3")
            self.assertTrue(info.full_msd)

        # Verify forward & backward on 32 kHz 0.4s segment_size (12800 samples)
        # both without intermediates (13 outputs) and with CoMBD intermediates (15 outputs).
        real = torch.randn(1, 1, 12800)
        fake = torch.randn_like(real, requires_grad=True)
        real_s, fake_s, real_m, fake_m = disc_32(real, fake)
        self.assertEqual(len(real_s), 13)
        self.assertEqual(len(fake_s), 13)
        for fmap_r in real_m[-5:]:
            self.assertEqual(len(fmap_r), 6)

        y_f2 = torch.randn(1, 1, 6400, requires_grad=True)
        y_f4 = torch.randn(1, 1, 3200, requires_grad=True)
        real_c, fake_c, real_mc, fake_mc = disc_32(
            real, fake, y_hat_intermediates=(y_f2, y_f4)
        )
        self.assertEqual(len(real_c), 15)
        self.assertEqual(len(fake_c), 15)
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

        # Verify DC invariance on both linear and log1p 32 kHz Multi-Band DiscriminatorR,
        # plus silence safety and dynamic-range boost on quiet breaths.
        dc = torch.tensor([[[0.07]]])
        for branch in (mrd_32[0], mrd_32[3]):
            branch.eval()
            base_mrd, base_fmaps = branch(real)
            shifted_mrd, shifted_fmaps = branch(real + dc)
            torch.testing.assert_close(shifted_mrd, base_mrd, atol=1e-5, rtol=1e-5)
            for a, b in zip(shifted_fmaps, base_fmaps, strict=True):
                torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
            branch.train()

        # Verify log1p branch stays finite and near-zero on silence while lifting quiet breaths.
        silence = torch.zeros(1, 1, 12800, requires_grad=True)
        sil_spec = mrd_32[3].spectrogram(silence)
        self.assertTrue(torch.isfinite(sil_spec).all())
        self.assertLess(sil_spec.max().item(), 0.01)
        sil_out, _ = mrd_32[3](silence)
        sil_out.mean().backward()
        self.assertTrue(torch.isfinite(silence.grad).all())

        loud = 0.2 * torch.randn(1, 1, 12800)
        quiet = 0.01 * torch.randn(1, 1, 12800)
        lin_ratio = mrd_32[2].spectrogram(quiet).mean() / mrd_32[2].spectrogram(loud).mean()
        log_ratio = mrd_32[3].spectrogram(quiet).mean() / mrd_32[3].spectrogram(loud).mean()
        self.assertGreater(log_ratio.item(), lin_ratio.item() * 2.5)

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
        self.assertEqual(len(real_sh), 15)
        self.assertEqual(len(fake_sh), 15)

        # Verify PQMF edge trimming eliminates reflect-padding asymmetry between
        # cropped real audio (PQMF after crop) and continuous CoMBD intermediates.
        full_wave = torch.randn(1, 1, 20000)
        start = 2000  # multiple of 4, far from full_wave borders
        crop_len = 12800 - DISC_JITTER_SHIFT
        crop_wave = full_wave[..., start : start + crop_len]
        for pqmf in disc_32.pqmf_scales:
            s = pqmf.subbands
            trimmed_from_crop = pqmf.trim_edges(pqmf(crop_wave))
            full_pqmf_slice = pqmf(full_wave)[..., start // s : (start + crop_len) // s]
            trimmed_from_full = pqmf.trim_edges(full_pqmf_slice)
            torch.testing.assert_close(
                trimmed_from_crop, trimmed_from_full, atol=1e-6, rtol=0.0
            )
        disc_32.eval()
        p2_cont = disc_32.pqmf_scales[0](full_wave)[..., start // 2 : (start + crop_len) // 2]
        p4_cont = disc_32.pqmf_scales[1](full_wave)[..., start // 4 : (start + crop_len) // 4]
        r_crop, f_cont, _, _ = disc_32(
            crop_wave, crop_wave, y_hat_intermediates=(p2_cont, p4_cont)
        )
        # CoMBD-Fs/2 (idx 1 vs 2) and CoMBD-Fs/4 (idx 3 vs 4): cropped-PQMF real and
        # continuous-PQMF intermediate must score identically.
        torch.testing.assert_close(r_crop[1], f_cont[2], atol=1e-5, rtol=0.0)
        torch.testing.assert_close(r_crop[3], f_cont[4], atol=1e-5, rtol=0.0)
        disc_32.train()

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
                    [
                        [1024, 160, 800],
                        [2048, 320, 1600],
                        [512, 64, 320],
                        *MRD_32K_LOG1P_RESOLUTIONS,
                    ],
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
                self.assertEqual(len(real_s), 15)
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

    def test_resume_appends_log1p_mrd_preserves_adam_and_warms_up_g(self):
        from rvc.train.train import build_optimizer_param_groups

        cfg32 = _tiny_config(32000)
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp) / "exp32k"
            exp_dir.mkdir()
            (exp_dir / "model_info.json").write_text(
                json.dumps({"speakers_id": 4}), encoding="utf-8"
            )
            args = parse_arguments(
                [
                    "--model-name",
                    "exp32k",
                    "--sample-rate",
                    "32000",
                    "--gpus",
                    "0",
                    "--total-steps",
                    "72000",
                    "--save-every-steps",
                    "1000",
                    "--batch-size",
                    "1",
                    "--v3-discriminator",
                    "--full-msd",
                    "--multiscale-mel-loss",
                    "--convert-pretrain",
                    "--default-pretrained",
                ]
            )
            args.experiment_dir = str(exp_dir)

            # Build a legacy 11-branch 32 kHz D (no log1p branches) and step its AdamW once.
            legacy_d = MultiPeriodDiscriminator(
                version="v3", full_msd=True, sample_rate=32000
            )
            legacy_d.discriminators = torch.nn.ModuleList(
                list(legacy_d.discriminators[:-legacy_d.num_log1p_mrd])
            )
            legacy_d.num_log1p_mrd = 0
            legacy_opt_d = torch.optim.AdamW(
                build_optimizer_param_groups(legacy_d), lr=1e-4
            )
            real = torch.randn(1, 1, 12800)
            fake = torch.randn(1, 1, 12800)
            r_s, f_s, _, _ = legacy_d(real, fake)
            discriminator_loss(r_s, f_s, return_details=False)[0].backward()
            legacy_opt_d.step()

            saved_d0_bias = legacy_d.discriminators[0].conv_post.bias.detach().clone()
            saved_mrd2_bias = legacy_d.discriminators[10].conv_post.bias.detach().clone()
            saved_mrd2_exp_avg = legacy_opt_d.state[
                legacy_d.discriminators[10].conv_post.bias
            ]["exp_avg"].clone()

            # Build matching G checkpoint at step 70000.
            net_g = Synthesizer(
                cfg32.data.filter_length // 2 + 1,
                cfg32.train.segment_size // cfg32.data.hop_length,
                **cfg32.model,
                use_f0=True,
                sr=32000,
                vocoder="HiFi-GAN",
                combd_projections=True,
            )
            opt_g = torch.optim.AdamW(build_optimizer_param_groups(net_g), lr=1e-4)
            scaler = torch.amp.GradScaler(enabled=False)
            g_ckpt = str(exp_dir / "G_70000.pth")
            d_ckpt = str(exp_dir / "D_70000.pth")
            save_checkpoint(
                net_g, opt_g, 1e-4, 5, g_ckpt, scaler, extra={"step": 70000, "epoch_step": 0}
            )
            save_checkpoint(
                legacy_d, legacy_opt_d, 1e-4, 5, d_ckpt, scaler, extra={"step": 70000}
            )

            info = discriminator_checkpoint_info(d_ckpt)
            self.assertIsNotNone(info)
            self.assertEqual(info.version, "v3")
            self.assertTrue(info.full_msd)

            trainer = Trainer(0, 1, args, cfg32, torch.device("cpu"))
            trainer.sampler = [None] * 100
            trainer.build_models(g_ckpt, d_ckpt)
            trainer.restore(g_ckpt, d_ckpt)

            # Existing 11 branches keep weights & AdamW state; appended 2 start fresh.
            self.assertEqual(len(trainer.net_d.discriminators), 13)
            self.assertTrue(
                torch.equal(trainer.net_d.discriminators[0].conv_post.bias, saved_d0_bias)
            )
            self.assertTrue(
                torch.equal(trainer.net_d.discriminators[10].conv_post.bias, saved_mrd2_bias)
            )
            self.assertTrue(
                torch.equal(
                    trainer.optim_d.state[trainer.net_d.discriminators[10].conv_post.bias]["exp_avg"],
                    saved_mrd2_exp_avg,
                )
            )
            self.assertNotIn(
                trainer.net_d.discriminators[11].conv_post.bias, trainer.optim_d.state
            )

            # Warmup starts at global_step=70000 and ramps 0 -> 1 over LOG1P_MRD_G_WARMUP_STEPS.
            self.assertEqual(trainer.log1p_mrd_warmup_start, 70000)
            self.assertAlmostEqual(trainer.log1p_mrd_g_weight(), 0.0, places=6)
            bw0 = trainer.generator_branch_weights(15)
            self.assertEqual(bw0, [1.0] * 13 + [0.0, 0.0])

            # Confirm step-0 warmup excludes the 2 new log1p branches from G loss while D trains them.
            fake_req = torch.randn(1, 1, 12800, requires_grad=True)
            y_f2 = torch.randn(1, 1, 6400)
            y_f4 = torch.randn(1, 1, 3200)
            r15, f15, fm_r, fm_g = trainer.net_d(
                real, fake_req, y_hat_intermediates=(y_f2, y_f4)
            )
            g_loss_w0 = generator_loss(f15, branch_weights=bw0)[0]
            g_loss_base = generator_loss(f15[:13])[0]
            torch.testing.assert_close(g_loss_w0, g_loss_base)
            fm_loss_w0 = feature_loss(fm_r, fm_g, branch_weights=bw0)
            fm_loss_base = feature_loss(fm_r[:13], fm_g[:13])
            torch.testing.assert_close(fm_loss_w0, fm_loss_base)

            # Step optim_d once and verify newly appended branches receive updates cleanly.
            trainer.optim_d.zero_grad(set_to_none=True)
            r15_d, f15_d, _, _ = trainer.net_d(
                real, fake.detach(), y_hat_intermediates=(y_f2, y_f4)
            )
            discriminator_loss(r15_d, f15_d, return_details=False)[0].backward()
            trainer.optim_d.step()
            self.assertIn(
                trainer.net_d.discriminators[11].conv_post.bias, trainer.optim_d.state
            )

            # Mid-warmup save & reload preserves log1p_mrd_warmup_start=70000.
            trainer.global_step = 70000 + LOG1P_MRD_G_WARMUP_STEPS // 2
            self.assertAlmostEqual(trainer.log1p_mrd_g_weight(), 0.5, places=6)
            g_mid = str(exp_dir / "G_70500.pth")
            d_mid = str(exp_dir / "D_70500.pth")
            save_checkpoint(
                trainer.net_g, trainer.optim_g, 1e-4, 5, g_mid, scaler,
                extra={"step": trainer.global_step, "epoch_step": 1},
            )
            save_checkpoint(
                trainer.net_d, trainer.optim_d, 1e-4, 5, d_mid, scaler,
                extra={
                    "step": trainer.global_step,
                    "log1p_mrd_warmup_start": trainer.log1p_mrd_warmup_start,
                },
            )
            resumed = Trainer(0, 1, args, cfg32, torch.device("cpu"))
            resumed.sampler = [None] * 100
            resumed.build_models(g_mid, d_mid)
            resumed.restore(g_mid, d_mid)
            self.assertEqual(resumed.log1p_mrd_warmup_start, 70000)
            self.assertAlmostEqual(resumed.log1p_mrd_g_weight(), 0.5, places=6)
            resumed.global_step = 70000 + LOG1P_MRD_G_WARMUP_STEPS
            self.assertAlmostEqual(resumed.log1p_mrd_g_weight(), 1.0, places=6)
            self.assertIsNone(resumed.generator_branch_weights(15))


if __name__ == "__main__":
    unittest.main()
