import os
import unittest
import threading
import tempfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from shared.extract import extract as extract_mod
from shared.predictors.RMVPE import RMVPE0Predictor
from shared.tpu import _weight_norm_forward_tpu, is_tpu_device
from shared.utils import (
    extract_embedding_features,
    extract_embedding_features_batch_tpu,
    load_embedding,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONTENTVEC_BIN = os.path.join(
    REPO_ROOT, "models", "embedders", "contentvec", "pytorch_model.bin"
)
RMVPE_PT = os.path.join(REPO_ROOT, "models", "predictors", "rmvpe_rvc.pt")


def _make_sine_clips(lengths, sr=16000):
    clips = []
    for idx, length in enumerate(lengths):
        t = np.arange(length, dtype=np.float32) / sr
        freq = 180.0 + 55.0 * idx
        wave = 0.25 * np.sin(2.0 * np.pi * freq * t) + 0.1 * np.sin(
            4.0 * np.pi * freq * t
        )
        clips.append(wave.astype(np.float32))
    return clips


class TPUExtractionTests(unittest.TestCase):
    def test_is_tpu_device(self):
        self.assertTrue(is_tpu_device("tpu"))
        self.assertTrue(is_tpu_device("tpu:0"))
        self.assertTrue(is_tpu_device("TPU:1"))
        self.assertFalse(is_tpu_device("cpu"))
        self.assertFalse(is_tpu_device("cuda:0"))
        self.assertFalse(is_tpu_device("xla:0"))
        self.assertFalse(is_tpu_device(None))
        self.assertFalse(is_tpu_device(torch.device("cpu")))

    def test_weight_norm_fallback_matches_native(self):
        torch.manual_seed(0)
        for shape, dim in (((16, 8, 5), 0), ((16, 8, 128), 2), ((8, 4), None)):
            v = torch.randn(shape, dtype=torch.float32)
            if dim is None:
                g = torch.randn((), dtype=torch.float32)
            else:
                g_shape = [1] * len(shape)
                g_shape[dim] = shape[dim]
                g = torch.randn(g_shape, dtype=torch.float32)
            expected = torch._weight_norm(v, g, -1 if dim is None else dim)
            actual = _weight_norm_forward_tpu(v, g, dim)
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    def test_resolve_extraction_devices(self):
        with patch.object(extract_mod, "tpu_available", return_value=True), patch.object(
            torch.cuda, "is_available", return_value=False
        ):
            self.assertEqual(extract_mod.resolve_extraction_devices("-"), ["tpu"])
            self.assertEqual(extract_mod.resolve_extraction_devices("tpu"), ["tpu"])
            self.assertEqual(extract_mod.resolve_extraction_devices("tpu:0"), ["tpu:0"])
            self.assertEqual(extract_mod.resolve_extraction_devices("0"), ["tpu"])
            self.assertEqual(extract_mod.resolve_extraction_devices("cpu"), ["cpu"])

        with patch.object(extract_mod, "tpu_available", return_value=False), patch.object(
            torch.cuda, "is_available", return_value=False
        ):
            self.assertEqual(extract_mod.resolve_extraction_devices("-"), ["cpu"])
            self.assertEqual(extract_mod.resolve_extraction_devices("0"), ["cuda:0"])
            with self.assertRaises(RuntimeError):
                extract_mod.resolve_extraction_devices("tpu")

    def test_tpu_selection_handles_strings_and_device_objects(self):
        cases = [("tpu", None), ("tpu:0", 0), ("tpu:2", 2),
                 (SimpleNamespace(type="tpu", index=1), 1)]
        for device, expected in cases:
            with self.subTest(device=device), patch.object(extract_mod, "require_tpu"), patch.object(
                extract_mod, "tpu_device"
            ) as select:
                extract_mod._process_device_chunks(
                    lambda: None, device, None, None, "v2", False, False, 2,
                    lambda n: None, lambda: False,
                )
                select.assert_called_once_with(expected)

    def test_compact_default_is_specific_to_tpu_rmvpe(self):
        cases = [
            ("tpu", None, True, True),
            ("tpu:0", "standard", False, False),
            ("tpu", "overlap", False, True),
            ("cpu", None, False, False),
            ("cpu", "compact", False, False),
        ]
        for device, override, compact, pooled in cases:
            with (
                self.subTest(device=device, override=override),
                patch.dict(os.environ),
                patch.object(extract_mod, "require_tpu"),
                patch.object(extract_mod, "tpu_device"),
                patch.object(extract_mod, "FeatureInput") as helper,
                patch.object(extract_mod, "load_audio_16k"),
                patch.object(extract_mod, "_save_chunk_outputs", return_value=1),
            ):
                os.environ.pop("RVC_TPU_PITCH_MODE", None)
                if override:
                    os.environ["RVC_TPU_PITCH_MODE"] = override
                compute = helper.return_value.compute_f0_batch
                compute.return_value = [np.zeros(1)]
                chunks = iter([[("a.wav", "a.npy", "b.npy", "c.npy", True, False)]])
                extract_mod._process_device_chunks(
                    lambda: next(chunks, None), device, "rmvpe", None, "v2",
                    True, False, 2, Mock(), lambda: False,
                )
                compute.assert_called_once()
                self.assertEqual(compute.call_args.kwargs["compact"], compact)
                self.assertEqual(compute.call_args.kwargs["head_pool"] is not None, pooled)

    def test_tpu_thread_limit_and_restore_on_failure(self):
        for requested, limit, expected in [(24, None, 8), (4, None, 4), (24, "2", 2)]:
            with (
                self.subTest(requested=requested, limit=limit),
                patch.dict(os.environ, {}, clear=False),
                patch.object(extract_mod, "_process_device_chunks", side_effect=ValueError("stop")),
                patch.object(torch, "get_num_threads", return_value=16),
                patch.object(torch, "set_num_threads") as set_threads,
            ):
                os.environ.pop("RVC_TPU_EXTRACT_THREADS", None)
                if limit is not None:
                    os.environ["RVC_TPU_EXTRACT_THREADS"] = limit
                with self.assertRaisesRegex(ValueError, "stop"):
                    extract_mod._run_device_pool(
                        [("a.wav",)], ["tpu"], "rmvpe", "contentvec", "v2",
                        requested, Mock(), True, True,
                    )
                self.assertEqual([c.args[0] for c in set_threads.call_args_list], [expected, 16])

    def test_tpu_extraction_method_guards(self):
        dummy_files = [("a.wav", "a.f0.npy", "a.f0v.npy", "a.emb.npy")]

        class _NoopProgress:
            def update(self, n):
                pass

            def set_description(self, s):
                pass

        with self.assertRaisesRegex(RuntimeError, "RMVPE"):
            extract_mod.run_unified_extraction(
                dummy_files,
                devices=["tpu"],
                f0_method="swift",
                embedder_model="contentvec",
                version="v2",
                threads=2,
                progress=_NoopProgress(),
            )

        with self.assertRaisesRegex(RuntimeError, "ContentVec"):
            extract_mod.run_unified_extraction(
                dummy_files,
                devices=["tpu"],
                f0_method="rmvpe",
                embedder_model="spin-v2",
                version="v2",
                threads=2,
                progress=_NoopProgress(),
            )

    @unittest.skipUnless(os.path.isfile(CONTENTVEC_BIN), "ContentVec weights not present")
    def test_contentvec_tpu_batch_matches_single_clip(self):
        # Mix lengths across two 64000-sample buckets, edge lengths (1 frame, silence,
        # exact bucket boundary), and partial batches (batch_size=2).
        clips = _make_sine_clips([400, 11234, 29100, 64000, 71321]) + [
            np.zeros(16000, dtype=np.float32)
        ]
        for version in ("v2", "v1"):
            model = load_embedding("contentvec", version).to("cpu").float().eval()
            conv = model.encoder.pos_conv_embed.conv
            plist = conv.parametrizations.weight
            w_native = plist[0].forward(plist.original0, plist.original1)
            w_tpu = _weight_norm_forward_tpu(plist.original1, plist.original0, plist[0].dim)
            torch.testing.assert_close(w_tpu, w_native, atol=1e-5, rtol=1e-5)

            with torch.no_grad():
                expected = [
                    extract_embedding_features(
                        model,
                        torch.from_numpy(clip).unsqueeze(0),
                        version,
                    )
                    .squeeze(0)
                    .numpy()
                    for clip in clips
                ]
            actual = extract_embedding_features_batch_tpu(
                model,
                clips,
                version=version,
                device=torch.device("cpu"),
                batch_size=2,
                bucket_samples=64000,
            )
            self.assertEqual(len(actual), len(expected))
            for idx, (act, exp) in enumerate(zip(actual, expected)):
                self.assertEqual(
                    act.shape, exp.shape, f"Shape mismatch for {version} clip {idx}"
                )
                np.testing.assert_allclose(
                    act,
                    exp,
                    atol=1e-4,
                    rtol=1e-4,
                    err_msg=f"Parity mismatch for {version} clip {idx}",
                )

    def test_benchmark_rejects_output_changes(self):
        from scripts.benchmark_tpu_extraction import matches_reference

        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / f"{i}.npy" for i in range(3)]
            ref = (np.array([1, 15]), np.array([0., 120.]), np.ones((1, 768)))
            for path, x in zip(paths, ref):
                np.save(path, x)
            self.assertTrue(matches_reference(ref, paths))
            for idx, delta in ((0, [0, 1]), (1, [0.001, 0]), (1, [0, 0.02]), (2, 0.1)):
                changed = list(ref)
                changed[idx] = ref[idx] + delta
                self.assertFalse(matches_reference(changed, paths))

    @unittest.skipUnless(os.path.isfile(RMVPE_PT), "RMVPE weights not present")
    def test_tpu_pitch_pipeline_preserves_mixed_lengths_and_order(self):
        predictor = RMVPE0Predictor(RMVPE_PT, device="cpu")
        # Exactly 320 frames, one frame longer, and a partial tail batch.
        clips = _make_sine_clips([51199, 16000, 51200, 16000]) + [np.zeros(8000, np.float32)]
        run = predictor.infer_from_audio_batch_tpu
        reference = run(clips, batch_size=2)
        main = threading.get_ident()
        shapes, heads = [], []
        unet = predictor.model.unet.register_forward_pre_hook(
            lambda mod, args: shapes.append((threading.get_ident(), args[0].shape[2]))
        )
        head = predictor.model.fc.register_forward_pre_hook(
            lambda mod, args: heads.append((threading.get_ident(), args[0].device.type, torch.is_grad_enabled()))
        )
        try:
            with ThreadPoolExecutor(1, initializer=torch.init_num_threads) as pool:
                for compact, sizes in [(False, [512, 512, 512]), (True, [320, 512, 320])]:
                    shapes.clear()
                    heads.clear()
                    results = run(clips, batch_size=2, head_pool=pool, compact=compact)
                    self.assertEqual(shapes, [(main, size) for size in sizes])
                    self.assertTrue(heads)
                    for thread, device, grad_enabled in heads:
                        self.assertNotEqual(thread, main)
                        self.assertEqual(device, "cpu")
                        self.assertFalse(grad_enabled)
                    self.assertEqual(len(results), len(reference))
                    for a, b in zip(results, reference):
                        np.testing.assert_array_equal(a > 0, b > 0)
                        np.testing.assert_allclose(a, b, rtol=0, atol=0.01)
                with patch.object(predictor.model.fc, "forward", side_effect=RuntimeError("head error")):
                    with self.assertRaisesRegex(RuntimeError, "head error"):
                        run(clips[-1:], batch_size=1, head_pool=pool, compact=True)
        finally:
            unet.remove()
            head.remove()

    @unittest.skipUnless(os.path.isfile(RMVPE_PT), "RMVPE weights not present")
    def test_rmvpe_tpu_batch_matches_single_clip(self):
        # Mix ultra-short (<32 frames -> replicate pad), silence, and lengths below/above
        # one 512-frame bucket (512 * 160 = 81920 samples) with a partial tail batch.
        clips = _make_sine_clips([1600, 18500, 44320, 91200]) + [
            np.zeros(16000, dtype=np.float32)
        ]
        predictor = RMVPE0Predictor(RMVPE_PT, device="cpu")
        expected = [predictor.infer_from_audio(clip, thred=0.03) for clip in clips]
        actual = predictor.infer_from_audio_batch_tpu(
            clips, thred=0.03, batch_size=2, bucket_step=512
        )
        self.assertEqual(len(actual), len(expected))
        for idx, (act, exp) in enumerate(zip(actual, expected)):
            self.assertEqual(act.shape, exp.shape, f"Shape mismatch for clip {idx}")
            np.testing.assert_allclose(
                act,
                exp,
                atol=1e-3,
                rtol=1e-4,
                err_msg=f"RMVPE F0 parity mismatch for clip {idx}",
            )

    @unittest.skipUnless(os.path.isfile(RMVPE_PT), "RMVPE weights not present")
    def test_rmvpe_groups_equal_boundaries_and_preserves_pitch(self):
        # Repeated lengths, a nonadjacent match, and one dummy row in the TPU batch.
        clips = _make_sine_clips([16000, 24000, 16320, 32000, 24160])
        predictor = RMVPE0Predictor(RMVPE_PT, device="cpu")
        expected = predictor.infer_from_audio_batch_tpu(clips, batch_size=1, bucket_step=256)
        shapes = []
        handle = predictor.model.fc.register_forward_pre_hook(
            lambda module, args: shapes.append(tuple(args[0].shape[:2]))
        )
        try:
            actual = predictor.infer_from_audio_batch_tpu(clips, batch_size=6, bucket_step=256)
        finally:
            handle.remove()
        self.assertCountEqual(shapes, [(2, 128), (2, 160), (1, 224)])
        for a, b in zip(actual, expected):
            np.testing.assert_array_equal(a > 0, b > 0)
            np.testing.assert_allclose(a, b, atol=0.01, rtol=0)

    @unittest.skipUnless(os.path.isfile(RMVPE_PT), "RMVPE weights not present")
    def test_rmvpe_tpu_batch_matches_chunked_mel2hidden(self):
        # Verify multi-chunk parity when padded mel length exceeds chunk_size.
        clips = _make_sine_clips([96000, 24000])
        predictor = RMVPE0Predictor(RMVPE_PT, device="cpu")
        expected = []
        with torch.no_grad():
            for clip in clips:
                mel = predictor.mel_extractor(
                    torch.as_tensor(clip, dtype=torch.float32).unsqueeze(0)
                )
                hidden = predictor.mel2hidden(mel, chunk_size=256).squeeze(0).numpy()
                expected.append(predictor.decode(hidden, thred=0.03))
        actual = predictor.infer_from_audio_batch_tpu(
            clips, thred=0.03, batch_size=2, bucket_step=256, chunk_size=256
        )
        self.assertEqual(len(actual), len(expected))
        for idx, (act, exp) in enumerate(zip(actual, expected)):
            self.assertEqual(act.shape, exp.shape, f"Shape mismatch for clip {idx}")
            np.testing.assert_allclose(
                act,
                exp,
                atol=1e-3,
                rtol=1e-4,
                err_msg=f"RMVPE chunked parity mismatch for clip {idx}",
            )

    @unittest.skipUnless(
        os.path.isfile(CONTENTVEC_BIN) and os.path.isfile(RMVPE_PT),
        "Model weights not present",
    )
    def test_extraction_safe_when_amp_autocast_unavailable(self):
        clip = _make_sine_clips([16000])[0]
        model = load_embedding("contentvec", "v2").to("cpu").float().eval()
        predictor = RMVPE0Predictor(RMVPE_PT, device="cpu")
        with patch.object(torch.amp, "is_autocast_available", return_value=False):
            emb = extract_embedding_features_batch_tpu(
                model, [clip], version="v2", device=torch.device("cpu"), batch_size=1
            )
            f0 = predictor.infer_from_audio_batch_tpu([clip], thred=0.03, batch_size=1)
        self.assertEqual(emb[0].shape[1], 768)
        self.assertTrue(np.isfinite(emb[0]).all())
        self.assertTrue(np.isfinite(f0[0]).all())


if __name__ == "__main__":
    unittest.main()
