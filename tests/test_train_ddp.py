"""CPU-only checks for the alternating RVC GAN training step."""

import contextlib
import io
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import mock_open, patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from rvc.train.data_utils import DistributedBucketSampler, TextAudioCollateMultiNSFsid
from rvc.train.mel_processing import spectrogram_torch
from rvc.train.train import (
    Trainer,
    available_cpu_count,
    ddp_reduce_dtype,
    make_compress_hook,
    parse_arguments,
    parse_gpu_ids,
    resolve_train_dtype,
    wrap_ddp,
)


class TinyGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(1, 1, 1)

    def forward(self, phone, lengths, pitch, pitchf, spec, spec_lengths, sid):
        z = self.conv(spec)
        mask = (torch.arange(z.size(-1)) < spec_lengths[:, None]).unsqueeze(1)
        zeros = torch.zeros_like(z)
        ids = torch.zeros_like(lengths)
        return z[:, :, :2], ids, None, mask, (z, z, zeros, zeros, zeros, zeros)


class TinyDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(1, 1, 1)

    def forward(self, real, fake):
        r, g = self.conv(real), self.conv(fake)
        return [r], [g], [[r]], [[g]]


def make_trainer(rank, world_size, grad_accum_steps=1):
    args = SimpleNamespace(
        train_dtype=torch.float32,
        benchmark=False,
        grad_accum_steps=grad_accum_steps,
    )
    config = SimpleNamespace(
        train=SimpleNamespace(segment_size=2, log_interval=100, c_kl=1.0),
        data=SimpleNamespace(hop_length=1),
    )
    device = torch.device("cpu")
    trainer = Trainer(rank, world_size, args, config, device)
    torch.manual_seed(123 + rank)
    g, d = TinyGenerator(), TinyDiscriminator()
    trainer.net_d_for_generator = d
    if world_size > 1:
        g = wrap_ddp(g, device, torch.float32, static_graph=grad_accum_steps == 1)
        d = wrap_ddp(d, device, torch.float32, static_graph=False)
    trainer.net_g, trainer.net_d = g, d
    trainer.freeze_discriminator = True
    trainer.optim_g = torch.optim.SGD(g.parameters(), lr=0.01)
    trainer.optim_d = torch.optim.SGD(d.parameters(), lr=0.01)
    trainer.scaler = torch.amp.GradScaler(enabled=False)
    trainer.mel_loss = lambda wave, fake, *_: (wave - fake).abs().mean()
    return trainer


def check_updates(rank, rendezvous):
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=45)
    )
    try:
        reference = make_trainer(0, 1)
        distributed = make_trainer(rank, 2)
        # Run beyond the first backward when DDP rebuilds its gradient buckets.
        for step in range(3):
            spec = torch.arange(20).reshape(4, 1, 5).float() / 10 + step
            lengths = torch.tensor([2, 3, 5, 4])
            batch = (spec, lengths, spec, spec, spec, lengths, spec, lengths, lengths)
            reference.train_step(batch)
            rank_batch = tuple(t.chunk(2)[rank] for t in batch)
            distributed.train_step(
                rank_batch, frame_count_cpu=float(rank_batch[5].sum().item())
            )
            for name in ("net_g", "net_d"):
                expected = getattr(reference, name).parameters()
                actual = getattr(distributed, name).parameters()
                for a, b in zip(actual, expected, strict=True):
                    torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)
    finally:
        dist.destroy_process_group()


def compare_accumulation(rank, world_size):
    reference = make_trainer(0, 1)
    accumulated = make_trainer(rank, world_size, grad_accum_steps=2)
    # Equal sizes, then uneven clip/frame counts, then a short final group.
    for step, sizes in enumerate(((4, 4), (4, 2), (2,))):
        spec = torch.arange(sum(sizes) * 5).reshape(-1, 1, 5).float() / 20 + step
        lengths = torch.tensor([2, 3, 5, 4, 5, 5, 2, 2])[:sum(sizes)]
        batch = (spec, lengths, spec, spec, spec, lengths, spec, lengths, lengths)
        reference.train_step(batch)
        for micro, tensors in enumerate(zip(*(t.split(sizes) for t in batch))):
            local = tuple(t.chunk(world_size)[rank] for t in tensors)
            stepped = accumulated.train_micro_step(
                local, micro, len(sizes), frame_count_cpu=float(local[5].sum())
            )
            assert stepped == (micro == len(sizes) - 1)
            assert accumulated.global_step == step + int(stepped)
        for name in ("net_g", "net_d"):
            expected = getattr(reference, name).parameters()
            actual = getattr(accumulated, name).parameters()
            for a, b in zip(actual, expected, strict=True):
                torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)
        if world_size == 1:
            torch.testing.assert_close(accumulated.loss_sums, reference.loss_sums)


def check_accumulated_updates(rank, rendezvous):
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=45)
    )
    try:
        compare_accumulation(rank, 2)
    finally:
        dist.destroy_process_group()


class TrainingDDPTests(unittest.TestCase):
    def test_accumulation_matches_ordinary_full_batch(self):
        compare_accumulation(0, 1)

    def test_accumulation_replays_crops_and_noise_once(self):
        trainer = make_trainer(0, 1, grad_accum_steps=2)
        spec = torch.arange(10).reshape(2, 1, 5).float()
        lengths = torch.tensor([5, 5])
        batch = (spec, lengths, spec, spec, spec, lengths, spec, lengths, lengths)
        seen = []

        def randomize(module, inputs, output):
            fake, ids, *rest = output
            return fake + torch.randn_like(fake), torch.randint_like(ids, 4), *rest

        def capture(module, inputs):
            seen.append(tuple(x.detach().clone() for x in inputs))

        trainer.net_g.register_forward_hook(randomize)
        trainer.net_d.register_forward_pre_hook(capture)
        with torch.random.fork_rng(devices=[]):
            for _ in range(2):
                torch.randn(2, 1, 2)
                torch.randint(4, (2,))
            expected_rng = torch.get_rng_state()

        for micro in range(2):
            trainer.train_micro_step(batch, micro, 2)

        self.assertEqual(len(seen), 4)
        torch.testing.assert_close(seen[:2], seen[2:])
        torch.testing.assert_close(torch.get_rng_state(), expected_rng)

    @patch("torch.cuda.is_available", return_value=False)
    def test_benchmark_arguments(self, _):
        args = ["--benchmark", "--model-name", "test", "--sample-rate", "40000", "--total-steps", "5"]
        parsed = parse_arguments(args)
        self.assertTrue(parsed.benchmark)
        self.assertEqual(parsed.grad_accum_steps, 1)
        self.assertEqual(parsed.ddp_bucket_cap_mb, 50)
        self.assertEqual(parsed.gpu_ids, [0])
        for extra in (
            ["--cleanup"],
            ["--gpus", "0-1"],
            ["--gpus", "0-0"],
            ["--gpus", "abc"],
            ["--grad-accum-steps", "0"],
            ["--ddp-bucket-cap-mb", "0"],
        ):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_arguments(args + extra)

    def test_parse_gpu_ids(self):
        self.assertEqual(parse_gpu_ids("0-1"), [0, 1])
        self.assertEqual(parse_gpu_ids("2"), [2])
        for bad in ("", "0-0", "-1", "0-a", "0-"):
            with self.assertRaises(ValueError):
                parse_gpu_ids(bad)

    @unittest.skipUnless(dist.is_gloo_available(), "requires Gloo")
    def test_two_ranks_match_combined_batch(self):
        with tempfile.TemporaryDirectory() as directory:
            url = (Path(directory) / "rendezvous").as_uri()
            mp.spawn(check_updates, args=(url,), nprocs=2)

    @unittest.skipUnless(dist.is_gloo_available(), "requires Gloo")
    def test_two_ranks_grad_accumulation_matches_combined_batch(self):
        with tempfile.TemporaryDirectory() as directory:
            url = (Path(directory) / "rendezvous").as_uri()
            mp.spawn(check_accumulated_updates, args=(url,), nprocs=2)

    def test_same_global_batch_and_balanced_lengths(self):
        class Clips:
            lengths = [105 + (i * 13) % 90 for i in range(23)] + [
                205 + (i * 17) % 90 for i in range(19)
            ]

            def __len__(self):
                return len(self.lengths)

        clips = Clips()

        def batches(size, ranks, rank):
            sampler = DistributedBucketSampler(clips, size, [100, 200, 300], ranks, rank)
            sampler.set_epoch(3, start_batch=1)
            return list(sampler)

        for full, left, right in zip(
            batches(8, 1, 0), batches(4, 2, 0), batches(4, 2, 1), strict=True
        ):
            self.assertEqual(full[::2], left)
            self.assertEqual(full[1::2], right)
            # Adjacent sorted clip lengths land on different ranks, bounding max-length skew.
            sorted_lengths = sorted((clips.lengths[idx] for idx in full), reverse=True)
            self.assertEqual(max(clips.lengths[idx] for idx in left), sorted_lengths[0])
            self.assertEqual(max(clips.lengths[idx] for idx in right), sorted_lengths[1])

    def test_precision_selection(self):
        with (
            patch("sys.platform", "linux"),
            patch.object(dist, "is_nccl_available", return_value=True),
            patch.object(torch.cuda.nccl, "version", return_value=(2, 20, 0)),
        ):
            # Auto compresses mixed-precision FP16/BF16 runs to BF16 on Ampere+ GPUs.
            args = SimpleNamespace(ddp_reduce_dtype="auto", train_dtype=torch.float16)
            self.assertEqual(
                ddp_reduce_dtype(args, [0, 1], capabilities=[(8, 0), (8, 6)]),
                torch.bfloat16,
            )
            # Auto falls back to safe pre-divided FP16 on Turing/Volta under FP16 training.
            self.assertEqual(
                ddp_reduce_dtype(args, [0, 1], capabilities=[(7, 5), (7, 5)]),
                torch.float16,
            )
            # Auto keeps full FP32 reductions when training in FP32.
            args.train_dtype = torch.float32
            self.assertEqual(
                ddp_reduce_dtype(args, [0, 1], capabilities=[(8, 0), (8, 0)]),
                torch.float32,
            )
            # BF16 training with heterogeneous GPUs falls back to FP32 when a GPU lacks BF16.
            args.train_dtype = torch.bfloat16
            self.assertEqual(
                ddp_reduce_dtype(args, [0, 1], capabilities=[(8, 0), (7, 5)]),
                torch.float32,
            )
            # Explicit bf16 errors on non-BF16 GPUs.
            args.ddp_reduce_dtype = "bf16"
            with self.assertRaises(ValueError):
                ddp_reduce_dtype(args, [0, 1], capabilities=[(8, 0), (7, 5)])

        # Windows/non-NCCL rejects explicit fp16 and keeps auto at fp32.
        with patch("sys.platform", "win32"):
            args = SimpleNamespace(ddp_reduce_dtype="auto", train_dtype=torch.float16)
            self.assertEqual(ddp_reduce_dtype(args, [0, 1]), torch.float32)
            args.ddp_reduce_dtype = "fp16"
            with self.assertRaises(ValueError):
                ddp_reduce_dtype(args, [0, 1])

    def test_resolve_train_dtype(self):
        train_dtype, export_dtype, unreliable = resolve_train_dtype(
            "fp16", cuda_available=True, bf16_supported=False, device_names=["NVIDIA GeForce GTX 1660 Ti"]
        )
        self.assertEqual(train_dtype, torch.float32)
        self.assertEqual(export_dtype, torch.float16)
        self.assertEqual(unreliable, ["NVIDIA GeForce GTX 1660 Ti"])

    def test_make_compress_hook_divides_before_fp16_cast(self):
        # Rank 0 has 100000 (> FP16 max 65504), rank 1 has 20000 -> mean is 60000 (fits in FP16).
        # Dividing in FP32 before casting avoids overflowing rank 0 to inf.
        buf = torch.tensor([100000.0, -80000.0], dtype=torch.float32)
        peer_half = torch.tensor([10000.0, -10000.0], dtype=torch.float16)

        class FakeBucket:
            def buffer(self):
                return buf

        class FakeWork:
            def __init__(self, tensor):
                self.tensor = tensor

            def get_future(self):
                fut = torch.futures.Future()
                fut.set_result([self.tensor + peer_half])
                return fut

        def fake_all_reduce(tensor, group=None, async_op=False):
            self.assertEqual(tensor.dtype, torch.float16)
            self.assertTrue(torch.isfinite(tensor).all())
            return FakeWork(tensor)

        hook = make_compress_hook(torch.float16)
        with (
            patch.object(dist, "get_world_size", return_value=2),
            patch.object(dist, "all_reduce", side_effect=fake_all_reduce),
        ):
            result = hook(None, FakeBucket()).wait()
        self.assertIs(result, buf)
        self.assertTrue(torch.isfinite(buf).all())
        torch.testing.assert_close(buf, torch.tensor([60000.0, -50000.0]), rtol=1e-2, atol=100.0)

    def test_gloo_frame_count_uses_cpu_scalar_without_touching_tensor(self):
        trainer = make_trainer(0, 1)
        trainer.world_size = 2

        class RaisingTensor:
            def sum(self, *args, **kwargs):
                raise AssertionError("Gloo should use precomputed CPU frame_count_cpu")

        seen = {}

        def fake_all_reduce(tensor, async_op=False):
            seen["tensor"] = tensor
            seen["async_op"] = async_op
            return SimpleNamespace(wait=lambda: None)

        with (
            patch.object(dist, "get_backend", return_value="gloo"),
            patch.object(dist, "all_reduce", side_effect=fake_all_reduce),
        ):
            state = trainer.start_frame_count_sync(RaisingTensor(), frame_count_cpu=42.0)
            result = trainer.finish_frame_count_sync(state)
        self.assertTrue(seen["async_op"])
        self.assertEqual(seen["tensor"].device.type, "cpu")
        self.assertAlmostEqual(result.item(), 21.0)

    def test_deferred_spec_matches_per_clip_stft(self):
        n_fft, hop, win = 2048, 400, 2048
        pad = (n_fft - hop) // 2
        wav1 = torch.randn(1, 5 * hop)
        wav2 = torch.randn(1, 3 * hop)
        ref1 = spectrogram_torch(wav1, n_fft, hop, win, center=False).squeeze(0)
        ref2 = spectrogram_torch(wav2, n_fft, hop, win, center=False).squeeze(0)

        p1 = torch.nn.functional.pad(wav1.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
        p2 = torch.nn.functional.pad(wav2.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
        collate = TextAudioCollateMultiNSFsid(
            defer_spec=True, filter_length=n_fft, hop_length=hop
        )
        batch = collate(
            [
                (p1, wav1, torch.zeros(5, 4), torch.zeros(5, dtype=torch.long), torch.zeros(5), torch.tensor([0])),
                (p2, wav2, torch.zeros(3, 4), torch.zeros(3, dtype=torch.long), torch.zeros(3), torch.tensor([0])),
            ]
        )
        spec_raw, spec_lengths = batch[4], batch[5]
        self.assertEqual(spec_lengths.tolist(), [5, 3])
        batched = spectrogram_torch(
            spec_raw.squeeze(1), n_fft, hop, win, center=False, padded=True
        )
        torch.testing.assert_close(batched[0, :, :5], ref1, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(batched[1, :, :3], ref2, atol=1e-5, rtol=1e-5)

    def test_available_cpu_count_respects_cgroup_v2(self):
        fake_open = mock_open(read_data="400000 100000\n")
        with (
            patch("os.cpu_count", return_value=64),
            patch("os.sched_getaffinity", return_value=set(range(64)), create=True),
            patch("builtins.open", fake_open),
        ):
            self.assertEqual(available_cpu_count(), 4)


if __name__ == "__main__":
    unittest.main()
