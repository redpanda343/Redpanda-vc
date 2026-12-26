import json
import unittest
from pathlib import Path

import torch

from rvc.algorithm.synthesizers import Synthesizer


def make_model(frames=100, sr=22000, combd_projections=False):
    config = Path(__file__).resolve().parents[1] / f"rvc/configs/{sr}.json"
    # Keep the real upsampling stages with smaller channels for CPU tests.
    settings = json.loads(config.read_text())["model"]
    settings.update(
        inter_channels=8, hidden_channels=8, filter_channels=16, n_layers=1,
        text_enc_hidden_dim=8, gin_channels=4, upsample_initial_channel=32,
        resblock_kernel_sizes=[3], resblock_dilation_sizes=[[1, 3, 5]],
    )
    return Synthesizer(
        17,
        frames,
        **settings,
        sr=sr,
        use_f0=True,
        combd_projections=combd_projections,
    )


class DecoderContextTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)

    def test_crop_alignment_and_short_clips(self):
        model = make_model()
        lengths = torch.tensor([160, 120, 111, 100])
        frames = torch.arange(160).float().expand(4, -1).clone()
        frames[frames >= lengths[:, None]] = -999
        z = frames[:, None].expand(-1, 8, -1)
        pitch = frames + 150
        decoded = []
        model.dec.register_forward_hook(lambda _, args, out: decoded.append((args, out)))
        with torch.no_grad():
            audio, ids = model._decode_segment(z, lengths, pitch, torch.zeros(4, 4, 1))
        (latent, f0), full = decoded[0]
        self.assertEqual(full.shape, (4, 1, 26400))
        self.assertEqual(audio.shape, (4, 1, 22000))
        torch.testing.assert_close(audio, full[..., 2200:-2200])
        self.assertTrue(10 <= ids[0] <= 50)
        self.assertEqual(ids[1:].tolist(), [10, 5, 0])
        torch.testing.assert_close(f0, latent[:, 0] + 150)
        torch.testing.assert_close(latent[:, 0, 10:-10], ids[:, None] + torch.arange(100.0))
        self.assertEqual(latent[2, 0, -1].item(), 106)
        self.assertEqual(latent[3, 0, 0].item(), 10)
        self.assertTrue((latent >= 0).all())

    def test_replay_and_backward(self):
        model = make_model()
        lengths = torch.tensor([136])
        inputs = (
            torch.randn(1, 136, 8), lengths, torch.ones(1, 136, dtype=torch.long),
            torch.full((1, 136), 150.0), torch.randn(1, 17, 136), lengths, torch.tensor([0]),
        )
        with torch.random.fork_rng(devices=[]):
            replay, replay_ids = model.discriminator_audio(*inputs)
        audio, ids, *_ = model(*inputs)
        torch.testing.assert_close(replay_ids, ids)
        torch.testing.assert_close(replay, audio)
        audio.square().mean().backward()
        grad = model.dec.conv_pre.weight.grad
        self.assertTrue(grad.isfinite().all())
        self.assertGreater(grad.norm().item(), 0)

    def test_short_preset_keeps_its_decoder_length(self):
        model = make_model(frames=36)
        sizes = []
        model.dec.register_forward_pre_hook(lambda _, args: sizes.append(args[0].size(-1)))
        with torch.no_grad():
            audio, _ = model._decode_segment(
                torch.randn(1, 8, 100), torch.tensor([100]),
                torch.full((1, 100), 150.0), torch.zeros(1, 4, 1),
            )
        self.assertEqual(sizes, [36])
        self.assertEqual(audio.shape, (1, 1, 7920))

    def test_32k_default_segment_context_and_combd_trim(self):
        model = make_model(frames=40, sr=32000, combd_projections=True)
        self.assertEqual(model.context_frames, 10)
        lengths = torch.tensor([100, 60, 51, 40])
        frames = torch.arange(100).float().expand(4, -1).clone()
        frames[frames >= lengths[:, None]] = -999
        z = frames[:, None].expand(-1, 8, -1)
        pitch = frames + 150
        decoded = []
        handle = model.dec.register_forward_hook(
            lambda _, args, out: decoded.append((args, out))
        )
        with torch.no_grad():
            audio, ids, (y_f2, y_f4) = model._decode_segment(
                z, lengths, pitch, torch.zeros(4, 4, 1), return_intermediates=True
            )
        handle.remove()
        (latent, f0), (full_audio, full_f2, full_f4) = decoded[0]
        self.assertEqual(full_audio.shape, (4, 1, 19200))
        self.assertEqual(full_f2.shape, (4, 1, 9600))
        self.assertEqual(full_f4.shape, (4, 1, 4800))
        self.assertEqual(audio.shape, (4, 1, 12800))
        self.assertEqual(y_f2.shape, (4, 1, 6400))
        self.assertEqual(y_f4.shape, (4, 1, 3200))
        torch.testing.assert_close(audio, full_audio[..., 3200:-3200])
        torch.testing.assert_close(y_f2, full_f2[..., 1600:-1600])
        torch.testing.assert_close(y_f4, full_f4[..., 800:-800])
        self.assertTrue(10 <= ids[0] <= 50)
        self.assertEqual(ids[1:].tolist(), [10, 5, 0])
        torch.testing.assert_close(f0, latent[:, 0] + 150)
        torch.testing.assert_close(latent[:, 0, 10:-10], ids[:, None] + torch.arange(40.0))
        self.assertEqual(latent[2, 0, -1].item(), 46)
        self.assertEqual(latent[3, 0, 0].item(), 10)
        self.assertTrue((latent >= 0).all())

        replay_lengths = torch.tensor([72])
        inputs = (
            torch.randn(1, 72, 8), replay_lengths, torch.ones(1, 72, dtype=torch.long),
            torch.full((1, 72), 150.0), torch.randn(1, 17, 72), replay_lengths, torch.tensor([0]),
        )
        with torch.random.fork_rng(devices=[]):
            replay, replay_ids, (replay_f2, replay_f4) = model.discriminator_audio(
                *inputs, return_intermediates=True
            )
        audio_fw, ids_fw, *_, (y_f2_fw, y_f4_fw) = model(
            *inputs, return_intermediates=True
        )
        torch.testing.assert_close(replay_ids, ids_fw)
        torch.testing.assert_close(replay, audio_fw)
        torch.testing.assert_close(replay_f2, y_f2_fw)
        torch.testing.assert_close(replay_f4, y_f4_fw)
        (
            audio_fw.square().mean()
            + y_f2_fw.square().mean()
            + y_f4_fw.square().mean()
        ).backward()
        for grad in (
            model.dec.conv_pre.weight.grad,
            model.dec.combd_projs[0].weight.grad,
            model.dec.combd_projs[1].weight.grad,
        ):
            self.assertTrue(grad.isfinite().all())
            self.assertGreater(grad.norm().item(), 0)
