import copy
import io
import json
import os
import pickle
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

from rvc.train.data_utils import DistributedBucketSampler, TextAudioLoaderMultiNSFsid
from rvc.train.dataset_progress import DatasetProgress
from rvc.train.process import index_features
from rvc.train.process.extract_model import extract_model
from rvc.train.tpu_optimizer import masked_adamw_step
from rvc.train.train import BUCKET_BOUNDARIES, Trainer, parse_arguments
from rvc.train.training_cache import (
    TrainingCache,
    audio_frames,
    pack_experiment,
    scan_audio_metadata,
)
from rvc.train.utils import HParams, load_checkpoint
from shared.extract.preparing_files import generate_filelist
from shared.preprocess.preprocess import speaker_ids
from shared.tools.training_backup import sync_experiment
from scripts.benchmark_tpu_training import training_args


class LargeTrainingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.root = self.base / "experiment"
        self.root.mkdir()
        config = Path("rvc/configs/40000.json").read_text()
        (self.root / "config.json").write_text(config)
        self.cfg = HParams(**json.loads(config))
        self.manifest = self.root / "filelist.txt"
        self.cfg.data.training_files = self.manifest

    def make_data(self, fmt="wav"):
        for folder in ("sliced_audios", "extracted", "f0", "f0_voiced"):
            (self.root / folder).mkdir()
        for i, sid in enumerate((12, 44, 44, 12)):
            stem = f"{sid}_{i}_0"
            name = f"{stem}.{fmt}"
            sf.write(self.root / "sliced_audios" / name, np.full(80000, 0.1 * i), 40000)
            feat = name if fmt == "flac" else stem
            np.save(self.root / "extracted" / f"{feat}.npy", np.full((100, 768), i, np.float32))
            np.save(self.root / "f0" / f"{name}.npy", np.full(200, i + 1, np.int64))
            np.save(self.root / "f0_voiced" / f"{name}.npy", np.full(200, i, np.float32))
        (self.root / "model_info.json").write_text(json.dumps({
            "embedder_model": "contentvec", "dataset_format": fmt,
            "speakers": {"a": 12, "b": 20, "c": 44},
        }))
        generate_filelist(self.root, 40000, 0)

    def test_sparse_and_filtered_speakers(self):
        self.assertEqual(speaker_ids({"44", "12", "3"}), {"3": 0, "12": 1, "44": 2})
        self.assertEqual(speaker_ids({"", "0", "8"}), {"": 0, "0": 1, "8": 2})
        self.make_data()
        first = self.manifest.read_text()
        (self.root / "G_1.pth").touch()
        generate_filelist(self.root, 40000, 0)
        self.assertEqual(self.manifest.read_text(), first)
        info = json.loads((self.root / "model_info.json").read_text())
        self.assertEqual(info["speakers"], {"a": 0, "c": 1})
        self.assertEqual(info["speakers_id"], 2)
        for line in first.splitlines():
            audio, *_, sid = line.split("|")
            self.assertEqual(int(sid), int(Path(audio).name.startswith("44_")))

    def test_existing_sparse_manifest_in_benchmark_and_training(self):
        self.make_data()
        metadata = self.root / "model_info.json"
        metadata.write_text('{"speakers_id": 1256}')
        rows = self.manifest.read_text().splitlines()
        self.manifest.write_text("\n".join(
            f"{line.rsplit('|', 1)[0]}|{sid}"
            for line, sid in zip(rows, [0, 1259, 1, 1259])
        ))
        originals = {path: path.read_bytes() for path in (metadata, self.manifest)}
        self.cfg.model.hidden_channels = self.cfg.model.inter_channels = 8
        self.cfg.model.filter_channels = self.cfg.model.upsample_initial_channel = 32
        for benchmark, cached in ((True, False), (True, True), (False, True)):
            with self.subTest(benchmark=benchmark, cached=cached), patch(
                "rvc.algorithm.discriminators.MultiPeriodDiscriminator",
                return_value=torch.nn.Linear(1, 1),
            ):
                trainer = self.trainer()
                trainer.args.benchmark = benchmark
                trainer.args.training_cache = cached
                trainer.build_data()
                trainer.build_models(None)
                self.assertEqual(trainer.dataset.speaker_ids, {0, 1, 1259})
                self.assertEqual(trainer.config.model.spk_embed_dim, 1260)
                embedding = trainer.generator().emb_g
                self.assertEqual(embedding.num_embeddings, 1260)
                self.assertEqual(embedding(torch.tensor([1259])).shape, (1, 256))
        for path, original in originals.items():
            self.assertEqual(path.read_bytes(), original)

        # Inference metadata and config must agree with the actual checkpoint.
        (self.base / "assets").mkdir()
        (self.base / "assets" / "config.json").write_text("{}")
        output = self.root / "inference.pth"
        with patch("rvc.train.process.extract_model.now_dir", str(self.base)):
            extract_model(ckpt={"emb_g.weight": embedding.weight}, model_path=output,
                          **trainer.export_arguments(1))
        exported = torch.load(output, weights_only=True)
        self.assertEqual(exported["speakers_id"], 1260)
        self.assertEqual(exported["config"][-3], 1260)

    def test_resume_appends_rows_preserving_weights_ema_and_optimizer(self):
        old = torch.nn.Module()
        old.emb_g = torch.nn.Embedding(1256, 4)
        opt = torch.optim.AdamW(old.parameters(), amsgrad=True)
        old.emb_g(torch.tensor([0, 1255])).sum().backward()
        opt.step()
        saved = old.emb_g.weight.detach()
        path = self.root / "G_1.pth"
        torch.save({
            "model": old.state_dict(), "optimizer": opt.state_dict(), "iteration": 1,
            "ema": {"weights": {"emb_g.weight": saved + 1}, "updates": 1},
        }, path)
        new = torch.nn.Module()
        new.emb_g = torch.nn.Embedding(1260, 4)
        fresh = new.emb_g.weight[1256:].detach().clone()
        resumed = torch.optim.AdamW(new.parameters(), amsgrad=True)
        *_, extra = load_checkpoint(path, new, resumed)
        torch.testing.assert_close(new.emb_g.weight, torch.cat((saved, fresh)))
        torch.testing.assert_close(extra["ema"]["weights"]["emb_g.weight"], torch.cat((saved + 1, fresh)))
        state = resumed.state[new.emb_g.weight]
        self.assertEqual(state["step"].item(), 1)
        for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            torch.testing.assert_close(state[key][:1256], opt.state[old.emb_g.weight][key])
            self.assertEqual(state[key][1256:].count_nonzero().item(), 0)
        new.emb_g(torch.tensor([1259])).sum().backward()
        resumed.step()
        self.assertEqual(state["step"].item(), 2)

    def test_cache_reuses_headers_and_invalidates_changed_audio(self):
        self.make_data()
        data = self.cfg.data
        cache = TrainingCache(data)
        with patch("soundfile.info", side_effect=AssertionError("reopened a header")):
            self.assertEqual(len(TrainingCache(data)), 4)
            self.assertEqual(len(TrainingCache(data, prepare=False)), 4)
        sf.write(cache[0][0], np.zeros(120000), 40000)
        self.assertEqual(TrainingCache(data).column("frames")[0], 300)
        self.manifest.write_text(self.manifest.read_text().splitlines()[1])
        self.assertEqual(len(TrainingCache(data)), 1)

    def test_dataset_progress_reaches_line_readers_before_completion(self):
        output = io.StringIO()
        with redirect_stderr(output), DatasetProgress(range(4), "Scanning") as bar:
            self.assertIn("0/4", output.getvalue())
            self.assertTrue(output.getvalue().endswith("\n"))
            bar.mininterval = 0
            for i in bar:
                if i == 1:
                    self.assertIn("1/4", output.getvalue().splitlines()[-1])
                    self.assertTrue(output.getvalue().endswith("\n"))
        self.assertIn("100%", output.getvalue())
        self.assertNotIn("\r", output.getvalue())

    def test_scan_build_and_validate_progress_only_on_leader(self):
        self.make_data()
        data = self.cfg.data
        with redirect_stderr(io.StringIO()) as output:
            TextAudioLoaderMultiNSFsid(data)
            TrainingCache(data)
            TrainingCache(data)
            pack_experiment(self.root)
            TrainingCache(data)
        for label in ("Scanning audio headers", "Building dataset cache",
                      "Validating dataset cache", "Packing training shards",
                      "Validating training shards"):
            self.assertRegex(output.getvalue(), rf"{label}.*100%.*4/4")
        with redirect_stderr(io.StringIO()) as quiet:
            TextAudioLoaderMultiNSFsid(data, show_progress=False)
            TrainingCache(data, prepare=False)
        self.assertEqual(quiet.getvalue(), "")

    def check_shards(self, fmt):
        self.make_data(fmt)
        data = self.cfg.data
        baseline = TextAudioLoaderMultiNSFsid(data)
        mapped = TextAudioLoaderMultiNSFsid(data, cache=TrainingCache(data))
        with patch("rvc.train.training_cache.SHARD_BYTES", 100):
            pack_experiment(self.root)
        packed = TextAudioLoaderMultiNSFsid(data, cache=TrainingCache(data))
        self.assertTrue(packed.audiopaths_and_text.packed)
        self.assertEqual(len(list((self.root / ".training-shards").glob("*.bin"))), 4)
        for dataset in (mapped, packed):
            np.testing.assert_array_equal(dataset.lengths, baseline.lengths)
            dataset[0]
            wire = pickle.dumps(dataset)
            self.assertLess(len(wire), 4096)
            worker = pickle.loads(wire)
            for i in (3, 0, 2, 1):
                for expected, actual in zip(baseline[i], worker[i]):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        np.save(baseline.audiopaths_and_text[0][1], np.ones((50, 768)))
        with self.assertRaisesRegex(RuntimeError, "Packed inputs changed"):
            TrainingCache(data)

    def test_packed_flac(self):
        self.check_shards("flac")

    def test_packed_wav(self):
        self.check_shards("wav")

    def trainer(self):
        args = parse_arguments([
            "--model-name", "test", "--sample-rate", "40000", "--gpus", "cpu",
            "--batch-size", "1", "--loader-workers", "0", "--training-cache",
            "--total-steps", "10", "--save-every-steps", "1",
        ])
        args.experiment_dir = self.root
        return Trainer(0, 1, args, self.cfg, torch.device("cpu"))

    def test_no_worker_loader_and_sampler_resume(self):
        self.make_data()
        trainer = self.trainer()
        trainer.build_data()
        self.assertEqual(trainer.loader.num_workers, 0)
        self.assertIsNone(trainer.loader.prefetch_factor)
        packed = list(trainer.batches())
        self.assertEqual(len(packed), 4)
        trainer.collate.pack_metadata = False
        for actual, reference in zip(packed, trainer.batches()):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        trainer.sampler.set_epoch(1)
        batches = list(trainer.sampler)
        trainer.sampler.set_epoch(1, 2)
        self.assertEqual(list(trainer.sampler), batches[2:])

    def test_resume_refuses_mixed_checkpoint_steps(self):
        trainer = self.trainer()
        trainer.net_d = trainer.net_g = trainer.optim_d = trainer.optim_g = None
        with patch("rvc.train.train.load_checkpoint", side_effect=[
            (None, None, None, 1, {}, {"step": step}) for step in (100, 200)
        ]), self.assertRaisesRegex(ValueError, "saved at step 100"):
            trainer.restore("G_1.pth", "D_1.pth")

    def test_benchmark_uses_extracted_files_and_requires_tpu(self):
        with self.assertRaises(FileNotFoundError):
            training_args(self.root, 4, 50)
        self.make_data()
        args = parse_arguments(training_args(self.root, 4, 50))
        self.assertEqual((args.model_name, args.gpus), ("experiment", "tpu"))
        self.assertEqual((args.sample_rate, args.version), (40000, "v2"))
        self.assertTrue(args.benchmark)
        self.manifest.write_text("mute40000.wav|mute.npy|pitch|voiced|0\n")
        with self.assertRaisesRegex(ValueError, "No real clips"):
            training_args(self.root, 4, 50)

    def test_benchmark_rejects_skips_and_nonfinite_loss(self):
        trainer = self.trainer()
        trainer.global_step = 2
        trainer.benchmark_losses = torch.tensor([10.0, 4.0])
        self.assertEqual(trainer.check_benchmark_updates(), [5.0, 2.0])
        trainer.device_skips["D"] = torch.tensor(1)
        with self.assertRaisesRegex(RuntimeError, "skipped"):
            trainer.check_benchmark_updates()
        trainer.device_skips.clear()
        trainer.benchmark_losses[0] = float("nan")
        with self.assertRaisesRegex(RuntimeError, "Unstable"):
            trainer.check_benchmark_updates()

    def test_100k_sampler_coverage(self):
        class Dataset:
            lengths = np.arange(100003) % 800 + 101

            def __len__(self):
                return len(self.lengths)

        data = Dataset()
        seen = set()
        steps = []
        for rank in range(8):
            sampler = DistributedBucketSampler(data, 4, list(BUCKET_BOUNDARIES), 8, rank)
            steps.append(len(sampler))
            seen.update(i for batch in sampler for i in batch)
        self.assertEqual(len(set(steps)), 1)
        self.assertEqual(len(seen), len(data))

    def test_streaming_kmeans_including_partial_final_batch(self):
        rng = np.random.default_rng(0)
        paths = []
        for i, n in enumerate((4, 39, 8)):
            path = self.base / f"{i}.npy"
            np.save(path, rng.standard_normal((n, 3)).astype("f"))
            paths.append(path)
        with patch.multiple(index_features, MAX_RAW_FRAMES=20, MAX_CENTERS=5, BATCH_FRAMES=10):
            fit = index_features.MiniBatchKMeans.partial_fit
            sizes = []

            def record(model, batch):
                sizes.append(len(batch))
                return fit(model, batch)

            with patch.object(index_features.MiniBatchKMeans, "partial_fit", record):
                centers = index_features.index_vectors(paths, 3, "Auto")
            self.assertEqual(sizes, [10] * 5 + [1])
            self.assertEqual(centers.shape, (5, 3))
            self.assertTrue(np.isfinite(centers).all())

    def test_device_adamw_updates_match_and_skip_without_drift(self):
        reference = torch.nn.Parameter(torch.tensor([0.35, 1.2]))
        actual = torch.nn.Parameter(reference.detach().clone())
        opt = torch.optim.AdamW([actual], betas=(0.8, 0.99), lr=0.001)
        expected = torch.optim.AdamW([reference], betas=(0.8, 0.99), lr=0.001)
        for step in range(12):
            reference.grad = torch.tensor([0.3 * step, -0.2])
            actual.grad = reference.grad.clone()
            expected.step()
            masked_adamw_step(opt, torch.tensor(True))
            torch.testing.assert_close(actual, reference, rtol=1e-6, atol=1e-7)
            for key, value in expected.state[reference].items():
                torch.testing.assert_close(opt.state[actual][key], value)
            before = actual.detach().clone()
            state = copy.deepcopy(opt.state_dict())
            actual.grad.fill_(float("nan"))
            masked_adamw_step(opt, torch.tensor(False))
            torch.testing.assert_close(actual, before, rtol=0, atol=0)
            torch.testing.assert_close(opt.state_dict(), state, rtol=0, atol=0)
            if step == 5:
                opt = torch.optim.AdamW([actual])
                opt.load_state_dict(state)

    def test_trainer_device_checks_no_host_scalar_and_skip(self):
        trainer = self.trainer()
        trainer.device_checks = True
        trainer.scaler = torch.amp.GradScaler(enabled=False)
        net = torch.nn.Linear(2, 1)
        optimizer = torch.optim.AdamW(net.parameters())
        before = copy.deepcopy(net.state_dict())
        for p in net.parameters():
            p.grad = torch.full_like(p, float("inf"))
        with patch.object(torch.Tensor, "item", side_effect=AssertionError("host sync")):
            trainer.finish_optimizer_step(optimizer, net, False, False, label="D")
        torch.testing.assert_close(net.state_dict(), before, rtol=0, atol=0)
        self.assertEqual(int(trainer.device_skips["D"]), 1)

    def test_checkpoint_only_backup_keeps_archived_data(self):
        self.make_data()
        drive, restored = self.base / "drive", self.base / "restored"
        TrainingCache(self.cfg.data)
        sync_experiment(self.root, drive, "backup")
        self.assertFalse((drive / ".training-cache").exists())
        self.assertFalse((drive / "sliced_audios").exists())
        (self.root / "G_1.pth").write_bytes(b"checkpoint")
        with patch("shared.tools.training_backup._archive", side_effect=AssertionError):
            sync_experiment(self.root, drive, "backup", include_dataset=False)
        sync_experiment(drive, restored, "restore")
        for source in self.root.rglob("*"):
            if source.is_file() and ".training-cache" not in source.parts:
                self.assertEqual(source.read_bytes(), (restored / source.relative_to(self.root)).read_bytes())

    def test_fast_audio_header_parser_matches_soundfile(self):
        samples = 40000 + 239  # non-multiple of hop=400
        hop, sr = 400, 40000
        audio = np.linspace(-0.5, 0.5, samples, dtype=np.float32)

        fast_cases = [
            ("pcm16.wav", "WAV", "PCM_16"),
            ("float.wav", "WAV", "FLOAT"),
            ("lossless.flac", "FLAC", "PCM_24"),
        ]
        for filename, fmt, subtype in fast_cases:
            path = self.base / filename
            sf.write(path, audio, sr, format=fmt, subtype=subtype)
            expected = sf.info(path).frames // hop
            with patch("soundfile.info", side_effect=AssertionError("should use fast header parser")):
                self.assertEqual(audio_frames(path, hop, sr), expected)

        # Wrong sample rate raises ValueError on the fast path too.
        wrong_sr = self.base / "wrong_sr.wav"
        sf.write(wrong_sr, audio, 24000, format="WAV", subtype="PCM_16")
        with self.assertRaisesRegex(ValueError, "Expected mono audio"):
            audio_frames(wrong_sr, hop, sr)

        # Stereo audio raises ValueError.
        stereo = self.base / "stereo.wav"
        sf.write(stereo, np.column_stack((audio, audio)), sr, format="WAV", subtype="PCM_16")
        with self.assertRaisesRegex(ValueError, "Expected mono audio"):
            audio_frames(stereo, hop, sr)

        # PCM_24 WAV falls back cleanly to soundfile size-based calculation.
        pcm24 = self.base / "pcm24.wav"
        sf.write(pcm24, audio, sr, format="WAV", subtype="PCM_24")
        self.assertEqual(audio_frames(pcm24, hop, sr), pcm24.stat().st_size // (3 * hop))

    def test_cache_fast_validate_skips_source_stats_and_checks_shards(self):
        self.make_data("wav")
        data = self.cfg.data
        TrainingCache(data)

        with patch("rvc.train.training_cache._matches", side_effect=AssertionError("should skip per-file stat")):
            fast = TrainingCache(data, validate=False)
            self.assertEqual(len(fast), 4)

        # Packed shards still verify shard file sizes even when validate=False.
        with patch("rvc.train.training_cache.SHARD_BYTES", 100):
            pack_experiment(self.root)
        with patch("rvc.train.training_cache._matches", side_effect=AssertionError("should skip per-file stat")):
            packed_fast = TrainingCache(data, validate=False)
            self.assertTrue(packed_fast.packed)
            self.assertEqual(len(packed_fast), 4)

        shard0 = self.root / ".training-shards" / "0.bin"
        shard0.write_bytes(shard0.read_bytes()[:-1])
        with self.assertRaisesRegex(RuntimeError, "Packed inputs changed"):
            TrainingCache(data, validate=False)

        args = parse_arguments([
            "--model-name", "test", "--sample-rate", "40000", "--gpus", "cpu",
            "--total-steps", "10", "--save-every-steps", "1",
            "--no-training-cache-validate",
        ])
        self.assertFalse(args.training_cache_validate)

    def test_vectorized_buckets_match_bisect_boundaries(self):
        lo, hi = BUCKET_BOUNDARIES[0], BUCKET_BOUNDARIES[-1]
        mid = BUCKET_BOUNDARIES[1]

        class BoundaryDataset:
            lengths = np.array([lo - 1, lo, lo + 1, mid, mid + 1, hi - 1, hi, hi + 1], dtype=np.int64)

            def __len__(self):
                return len(self.lengths)

        ds = BoundaryDataset()
        sampler = DistributedBucketSampler(ds, batch_size=1, boundaries=list(BUCKET_BOUNDARIES), num_replicas=1, rank=0)
        # lo - 1 and lo are <= lo (excluded), hi + 1 is > hi (excluded).
        included = sorted(idx for bucket in sampler.buckets for idx in bucket)
        self.assertEqual(included, [2, 3, 4, 5, 6])

    def test_uniform_wav_stat_only_and_mixed_fallback(self):
        hop, sr = 240, 24000
        # 1) Uniform FLOAT WAV folder (> _UNIFORM_WAV_MIN_FILES) uses stat-only after 5 probes.
        uniform_dir = self.base / "uniform_float"
        uniform_dir.mkdir()
        uniform_paths = []
        expected = {}
        for i in range(25):
            p = uniform_dir / f"0_{i}_0.wav"
            samples = 24000 + i * 37
            sf.write(p, np.zeros(samples, dtype=np.float32), sr, format="WAV", subtype="FLOAT")
            uniform_paths.append(str(p))
            expected[str(p)] = samples // hop

        open_calls = []
        real_open = os.open

        def counting_open(path, *args, **kwargs):
            open_calls.append(str(path))
            return real_open(path, *args, **kwargs)

        with patch("os.open", side_effect=counting_open):
            scanned = scan_audio_metadata(
                uniform_paths, hop, sr, desc="Test", total=len(uniform_paths), enabled=False
            )
        # Only the 5 evenly spaced sample files should be opened; all 25 match exact frames.
        self.assertEqual(len(open_calls), 5)
        for p, frames in expected.items():
            self.assertEqual(scanned[p][0], frames)

        # 2) Mixed PCM_16 + FLOAT folder detects non-uniform layout and opens every file.
        mixed_dir = self.base / "mixed_wav"
        mixed_dir.mkdir()
        mixed_paths = []
        mixed_expected = {}
        for i in range(20):
            p = mixed_dir / f"0_{i}_0.wav"
            samples = 24000 + i * 50
            subtype = "FLOAT" if i % 2 == 0 else "PCM_16"
            sf.write(p, np.zeros(samples, dtype=np.float32), sr, format="WAV", subtype=subtype)
            mixed_paths.append(str(p))
            mixed_expected[str(p)] = samples // hop

        scanned_mixed = scan_audio_metadata(
            mixed_paths, hop, sr, desc="Test", total=len(mixed_paths), enabled=False
        )
        for p, frames in mixed_expected.items():
            self.assertEqual(scanned_mixed[p][0], frames)

    def test_parallel_inode_ordered_cache_build_and_validate(self):
        # > 256 unique WAV files exercises inode ordering + ThreadPoolExecutor in both build and validate.
        wav_dir = self.root / "sliced_audios"
        wav_dir.mkdir()
        hop, sr = 400, 40000
        audio = np.zeros(40000, dtype=np.float32)
        lines = []
        for i in range(300):
            p = wav_dir / f"0_{i}_0.wav"
            sf.write(p, audio, sr, format="WAV", subtype="PCM_16")
            lines.append(f"{p}|feat_{i}.npy|f0_{i}.npy|f0v_{i}.npy|0")
        self.manifest.write_text("\n".join(lines) + "\n")
        cache = TrainingCache(self.cfg.data, validate=True)
        self.assertEqual(len(cache), 300)
        self.assertTrue((cache.column("frames") == 100).all())
        # Second open hits threaded _matches() validation.
        cache2 = TrainingCache(self.cfg.data, validate=True)
        self.assertEqual(len(cache2), 300)
