import json
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import gradio as gr
import torch

import core
from rvc.configs import config as config_mod
from shared import tpu as tpu_mod
from tabs.settings.sections import precision as precision_mod
from tabs.train import rvc as train_rvc_mod


class TPUWebUIAndCommandsTests(unittest.TestCase):
    def test_tpu_available_skips_accelerator_probe_when_autoload_disabled(self):
        fake_acc = MagicMock()
        with (
            patch.object(tpu_mod, "torch_tpu_installed", return_value=True),
            patch.object(tpu_mod, "_count_local_tpu_dev_nodes", return_value=0),
            patch.object(tpu_mod, "_probe_tpu_info_chips", return_value=(None, 0, None)),
            patch.dict(os.environ, {"RVC_TPU_DISABLE_AUTOLOAD": "1"}, clear=True),
            patch.object(torch, "accelerator", fake_acc, create=True),
        ):
            self.assertFalse(tpu_mod.tpu_available())
            fake_acc.current_accelerator.assert_not_called()

    def test_detect_local_tpu_chips_and_info_summary(self):
        with (
            patch.object(tpu_mod, "torch_tpu_installed", return_value=True),
            patch.object(tpu_mod, "_probe_tpu_info_chips", return_value=("v6e", 8, 32)),
        ):
            self.assertEqual(tpu_mod.detect_local_tpu_chips(), ("v6e", 8, 32))
            self.assertEqual(
                tpu_mod.get_tpu_info(), "TPU v6e (8 chips, 32 GB HBM each) [TorchTPU]"
            )

        with (
            patch.object(tpu_mod, "torch_tpu_installed", return_value=True),
            patch.object(tpu_mod, "_probe_tpu_info_chips", return_value=(None, 0, None)),
            patch.object(tpu_mod, "_count_local_tpu_dev_nodes", return_value=4),
            patch.dict(
                os.environ,
                {"TPU_ACCELERATOR_TYPE": "v5litepod-4"},
                clear=False,
            ),
        ):
            self.assertEqual(tpu_mod.detect_local_tpu_chips(), ("v5litepod", 4, None))
            self.assertEqual(
                tpu_mod.get_tpu_info(), "TPU v5litepod (4 chips) [TorchTPU]"
            )

    def test_is_tpu_spec_matrix(self):
        with patch.object(tpu_mod, "tpu_available", return_value=True):
            self.assertTrue(tpu_mod.is_tpu_spec("tpu", cuda_available=False))
            self.assertTrue(tpu_mod.is_tpu_spec("TPU:0", cuda_available=False))
            self.assertTrue(tpu_mod.is_tpu_spec("-", cuda_available=False))
            self.assertTrue(tpu_mod.is_tpu_spec("0", cuda_available=False))
            self.assertFalse(tpu_mod.is_tpu_spec("cpu", cuda_available=False))
            self.assertFalse(tpu_mod.is_tpu_spec("0", cuda_available=True))
            self.assertTrue(tpu_mod.is_tpu_spec("tpu", cuda_available=True))

        with patch.object(tpu_mod, "tpu_available", return_value=False):
            self.assertFalse(tpu_mod.is_tpu_spec("0", cuda_available=False))
            self.assertFalse(tpu_mod.is_tpu_spec("-", cuda_available=False))
            self.assertTrue(tpu_mod.is_tpu_spec("tpu", cuda_available=False))

    def test_subprocess_env_reenables_torchtpu_for_children(self):
        parent_env = {
            "PATH": "/usr/bin",
            "RVC_TPU_DISABLE_AUTOLOAD": "1",
            "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
        }
        child_env = tpu_mod.subprocess_env(use_tpu=True, base_env=parent_env)
        self.assertNotIn("RVC_TPU_DISABLE_AUTOLOAD", child_env)
        self.assertEqual(child_env["TORCH_DEVICE_BACKEND_AUTOLOAD"], "1")
        self.assertEqual(child_env["TORCH_TPU_DEFER_AND_FUSE"], "1")
        self.assertIn("TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT", child_env)

    def test_parse_and_collect_tpu_distributed_env(self):
        sample_stdout = "\n".join(
            [
                "# comment",
                "TORCH_TPU_TOPOLOGY=2,2,1",
                "export TORCH_TPU_SLICEBUILDER_ADDRESSES='10.0.0.1:8476,10.0.0.2:8476'",
                "RANK=0",
                "LOCAL_RANK=0",
                "LOCAL_WORLD_SIZE=4",
            ]
        )
        parsed = tpu_mod.parse_tpu_distributed_env_output(sample_stdout)
        self.assertEqual(
            parsed,
            {
                "TORCH_TPU_TOPOLOGY": "2,2,1",
                "TORCH_TPU_SLICEBUILDER_ADDRESSES": "10.0.0.1:8476,10.0.0.2:8476",
            },
        )

        fake_proc = SimpleNamespace(returncode=0, stdout=sample_stdout, stderr="")
        with patch.object(tpu_mod.subprocess, "run", return_value=fake_proc) as run_mock:
            env = tpu_mod.collect_tpu_distributed_env(
                "/venv/bin/python",
                base_env={
                    "RVC_TPU_DISABLE_AUTOLOAD": "1",
                    "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
                },
            )
        run_mock.assert_called_once()
        called_cmd = run_mock.call_args.args[0]
        self.assertEqual(called_cmd, ["/venv/bin/python", "-m", "torch.tpu.distributed"])
        called_env = run_mock.call_args.kwargs["env"]
        self.assertNotIn("RVC_TPU_DISABLE_AUTOLOAD", called_env)
        self.assertEqual(called_env["TORCH_DEVICE_BACKEND_AUTOLOAD"], "1")
        self.assertEqual(env["TORCH_TPU_TOPOLOGY"], "2,2,1")
        self.assertEqual(
            env["TORCH_TPU_SLICEBUILDER_ADDRESSES"],
            "10.0.0.1:8476,10.0.0.2:8476",
        )

    def test_config_helpers_on_tpu_host(self):
        with (
            patch.object(torch.cuda, "is_available", return_value=False),
            patch.object(torch.cuda, "device_count", return_value=0),
            patch.object(config_mod, "tpu_available", return_value=True),
            patch.object(
                config_mod, "detect_local_tpu_chips", return_value=("v5e", 4, 16)
            ),
            patch.object(
                config_mod,
                "get_tpu_info",
                return_value="TPU v5e (4 chips, 16 GB HBM each) [TorchTPU]",
            ),
        ):
            self.assertTrue(config_mod.is_tpu_host())
            self.assertEqual(config_mod.get_tpu_chip_count(), 4)
            self.assertEqual(config_mod.get_number_of_gpus(), "tpu")
            self.assertEqual(
                config_mod.get_gpu_info(),
                "TPU v5e (4 chips, 16 GB HBM each) [TorchTPU]",
            )
            self.assertEqual(config_mod.max_vram_gpu(0), 16)

    def test_build_train_command_sanitizes_cuda_flags_and_supports_multichip_torchrun(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            logs_dir = os.path.join(tmpdir, "logs", "tpu_proj")
            os.makedirs(logs_dir, exist_ok=True)
            with open(os.path.join(logs_dir, "config.json"), "w", encoding="utf-8") as f:
                json.dump({"model": {"text_enc_hidden_dim": 768}}, f)
            cwd = os.getcwd()
            try:
                os.chdir(tmpdir)
                single_cmd = core._build_train_command(
                    model_name="tpu_proj",
                    save_only_latest=True,
                    save_every_weights=True,
                    total_steps=200,
                    sample_rate=40000,
                    batch_size=8,
                    gpu="tpu",
                    pretrained=False,
                    cleanup=False,
                    cache_data_in_gpu=True,
                    torch_compile="both",
                    cuda_graphs=True,
                    allow_tf32=True,
                    cudnn_benchmark=True,
                    pad_to_frames=128,
                    ddp_autotune=True,
                    nccl_diagnostics=True,
                    tpu_chips=1,
                )
                multi_cmd = core._build_train_command(
                    model_name="tpu_proj",
                    save_only_latest=True,
                    save_every_weights=True,
                    total_steps=200,
                    sample_rate=40000,
                    batch_size=8,
                    gpu="tpu:0",
                    pretrained=False,
                    cleanup=False,
                    torch_compile="decoder",
                    pad_to_frames=128,
                    tpu_chips=4,
                )
                with self.assertRaisesRegex(ValueError, "FP16 gradient communication"):
                    core._build_train_command(
                        model_name="tpu_proj",
                        save_only_latest=True,
                        save_every_weights=True,
                        total_steps=200,
                        sample_rate=40000,
                        batch_size=8,
                        gpu="tpu",
                        pretrained=False,
                        cleanup=False,
                        ddp_reduce_dtype="fp16",
                        tpu_chips=4,
                    )
            finally:
                os.chdir(cwd)

        self.assertEqual(single_cmd[:2], [sys.executable, os.path.join("rvc", "train", "train.py")])
        self.assertEqual(single_cmd[single_cmd.index("--gpus") + 1], "tpu")
        self.assertEqual(single_cmd[single_cmd.index("--torch-compile") + 1], "both")
        self.assertEqual(single_cmd[single_cmd.index("--pad-to-frames") + 1], "128")
        for forbidden in (
            "--cache-data-in-gpu",
            "--cuda-graphs",
            "--allow-tf32",
            "--cudnn-benchmark",
            "--ddp-autotune",
            "--nccl-diagnostics",
        ):
            self.assertNotIn(forbidden, single_cmd)

        self.assertEqual(
            multi_cmd[:7],
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc_per_node",
                "4",
                os.path.join("rvc", "train", "train.py"),
            ],
        )
        self.assertEqual(multi_cmd[multi_cmd.index("--gpus") + 1], "tpu")
        self.assertEqual(multi_cmd[multi_cmd.index("--torch-compile") + 1], "decoder")

    def test_run_extract_script_passes_tpu_env_and_guards_methods(self):
        fake_res = SimpleNamespace(returncode=0)
        with (
            patch.dict(
                os.environ,
                {"RVC_TPU_DISABLE_AUTOLOAD": "1", "TORCH_DEVICE_BACKEND_AUTOLOAD": "0"},
                clear=False,
            ),
            patch.object(core.subprocess, "run", return_value=fake_res) as run_mock,
        ):
            msg = core.run_extract_script(
                model_name="demo",
                f0_method="rmvpe",
                cpu_cores=4,
                gpu="tpu",
                sample_rate=40000,
                embedder_model="contentvec",
                include_mutes=2,
                version="v2",
            )
            self.assertIn("extracted successfully", msg)
            run_mock.assert_called_once()
            cmd = run_mock.call_args.args[0]
            env = run_mock.call_args.kwargs["env"]
            self.assertEqual(cmd[5], "tpu")
            self.assertNotIn("RVC_TPU_DISABLE_AUTOLOAD", env)
            self.assertEqual(env["TORCH_DEVICE_BACKEND_AUTOLOAD"], "1")

            with self.assertRaisesRegex(ValueError, "RMVPE"):
                core.run_extract_script(
                    model_name="demo",
                    f0_method="swift",
                    cpu_cores=4,
                    gpu="tpu",
                    sample_rate=40000,
                    embedder_model="contentvec",
                )
            with self.assertRaisesRegex(ValueError, "ContentVec"):
                core.run_extract_script(
                    model_name="demo",
                    f0_method="rmvpe",
                    cpu_cores=4,
                    gpu="tpu",
                    sample_rate=40000,
                    embedder_model="spin-v2",
                )

    def test_start_train_script_forwards_tpu_env_and_torchrun_command(self):
        fake_dist_env = {
            "TORCH_DEVICE_BACKEND_AUTOLOAD": "1",
            "TORCH_TPU_TOPOLOGY": "2,2,1",
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            logs_dir = os.path.join(tmpdir, "logs", "tpu_proj")
            os.makedirs(logs_dir, exist_ok=True)
            with open(os.path.join(logs_dir, "config.json"), "w", encoding="utf-8") as f:
                json.dump({"model": {"text_enc_hidden_dim": 768}}, f)
            cwd = os.getcwd()
            try:
                os.chdir(tmpdir)
                with (
                    patch.object(
                        tpu_mod,
                        "collect_tpu_distributed_env",
                        return_value=fake_dist_env,
                    ) as dist_env_mock,
                    patch.object(
                        core, "start_training", return_value="Training started"
                    ) as start_mock,
                ):
                    result = core.start_train_script(
                        model_name="tpu_proj",
                        save_only_latest=True,
                        save_every_weights=True,
                        total_steps=50,
                        sample_rate=40000,
                        batch_size=4,
                        gpu="tpu",
                        pretrained=False,
                        cleanup=False,
                        tpu_chips=4,
                    )
            finally:
                os.chdir(cwd)
        self.assertEqual(result, "Training started")
        dist_env_mock.assert_called_once_with(sys.executable)
        start_mock.assert_called_once()
        launched_cmd = start_mock.call_args.args[0]
        self.assertIn("torch.distributed.run", launched_cmd)
        self.assertIn("--nproc_per_node", launched_cmd)
        self.assertEqual(launched_cmd[launched_cmd.index("--nproc_per_node") + 1], "4")
        self.assertEqual(start_mock.call_args.kwargs["env"], fake_dist_env)

    def test_webui_renders_tpu_controls_and_hides_cuda_only_options(self):
        with (
            patch.object(train_rvc_mod, "is_tpu_host", return_value=True),
            patch.object(train_rvc_mod, "get_tpu_chip_count", return_value=8),
            patch.object(train_rvc_mod, "get_number_of_gpus", return_value="tpu"),
            patch.object(
                train_rvc_mod,
                "get_gpu_info",
                return_value="TPU v6e (8 chips, 32 GB HBM each) [TorchTPU]",
            ),
            patch.object(train_rvc_mod, "max_vram_gpu", return_value=32),
            patch.object(precision_mod, "is_tpu_host", return_value=True),
            patch.object(precision_mod, "get_precision", return_value="fp16"),
        ):
            with gr.Blocks() as demo:
                train_rvc_mod.rvc_train_tab()
                precision_mod.precision_tab()

            by_label = {
                getattr(block, "label", None): block
                for block in demo.blocks.values()
                if getattr(block, "label", None) is not None
            }
            self.assertEqual(by_label["Device (GPU / TPU)"].value, "tpu")
            self.assertEqual(
                by_label["Accelerator Information"].value,
                "TPU v6e (8 chips, 32 GB HBM each) [TorchTPU]",
            )
            self.assertTrue(by_label["TPU Chips"].visible)
            self.assertEqual(by_label["TPU Chips"].value, 1)
            self.assertEqual(by_label["Pitch extraction algorithm"].value, "rmvpe")
            self.assertEqual(
                [c[1] for c in by_label["Pitch extraction algorithm"].choices],
                ["rmvpe"],
            )
            self.assertEqual(
                [c[1] for c in by_label["Embedder Model"].choices],
                ["contentvec"],
            )
            self.assertFalse(by_label["Cache Dataset in GPU"].visible)
            self.assertFalse(by_label["CUDA Graphs"].visible)
            self.assertFalse(by_label["cuDNN autotuning"].visible)
            self.assertFalse(by_label["Allow TF32"].visible)
            self.assertFalse(by_label["Tune DDP bucket size"].visible)
            self.assertFalse(by_label["NCCL diagnostics"].visible)
            self.assertEqual(by_label["Pad to a multiple of frames"].value, 128)
            self.assertEqual(
                [c[1] for c in by_label["DDP Gradient Precision"].choices],
                ["auto", "bf16", "fp32"],
            )
            self.assertEqual(
                [c[1] for c in by_label["Precision"].choices],
                ["bf16", "fp32"],
            )
            self.assertEqual(by_label["Precision"].value, "bf16")

    def test_webui_preserves_cuda_controls_on_gpu_host(self):
        with (
            patch.object(train_rvc_mod, "is_tpu_host", return_value=False),
            patch.object(train_rvc_mod, "get_tpu_chip_count", return_value=0),
            patch.object(train_rvc_mod, "get_number_of_gpus", return_value="0-1"),
            patch.object(
                train_rvc_mod,
                "get_gpu_info",
                return_value="0: NVIDIA RTX 4090 (24 GB)\n1: NVIDIA RTX 4090 (24 GB)",
            ),
            patch.object(train_rvc_mod, "max_vram_gpu", return_value=24),
            patch.object(precision_mod, "is_tpu_host", return_value=False),
            patch.object(precision_mod, "get_precision", return_value="fp16"),
        ):
            with gr.Blocks() as demo:
                train_rvc_mod.rvc_train_tab()
                precision_mod.precision_tab()

            by_label = {
                getattr(block, "label", None): block
                for block in demo.blocks.values()
                if getattr(block, "label", None) is not None
            }
            self.assertEqual(by_label["Device (GPU / TPU)"].value, "0-1")
            self.assertFalse(by_label["TPU Chips"].visible)
            self.assertEqual(
                [c[1] for c in by_label["Pitch extraction algorithm"].choices],
                ["swift", "rmvpe"],
            )
            self.assertEqual(
                [c[1] for c in by_label["Embedder Model"].choices],
                ["contentvec", "spin-v2"],
            )
            self.assertTrue(by_label["Cache Dataset in GPU"].visible)
            self.assertTrue(by_label["CUDA Graphs"].visible)
            self.assertTrue(by_label["cuDNN autotuning"].visible)
            self.assertTrue(by_label["Allow TF32"].visible)
            self.assertTrue(by_label["Tune DDP bucket size"].visible)
            self.assertTrue(by_label["NCCL diagnostics"].visible)
            self.assertEqual(by_label["Pad to a multiple of frames"].value, 0)
            self.assertEqual(
                [c[1] for c in by_label["DDP Gradient Precision"].choices],
                ["auto", "bf16", "fp16", "fp32"],
            )
            self.assertEqual(
                [c[1] for c in by_label["Precision"].choices],
                ["fp32", "fp16", "bf16"],
            )
            self.assertEqual(by_label["Precision"].value, "fp16")


if __name__ == "__main__":
    unittest.main()
