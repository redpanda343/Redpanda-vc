import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from click.testing import CliRunner

from rvc.train.train import (
    CONVERT_PRETRAIN_EMB_BOOST_MAX,
    SPEAKER_COND_BOOST_MAX,
    SPEAKER_COND_BOOST_STEPS,
    SPEAKER_EMB_BOOST_MIN,
    Trainer,
    build_optimizer_param_groups,
    parse_arguments,
    speaker_cond_lr_multiplier,
)
from rvc.train.utils import HParams, load_checkpoint, save_checkpoint


class _DummyCondBlock(torch.nn.Module):
    def __init__(self, gin_channels: int):
        super().__init__()
        self.cond_layer = torch.nn.Conv1d(gin_channels, 8, 1)
        self.proj = torch.nn.Conv1d(4, 4, 1)


class _DummyDecoder(torch.nn.Module):
    def __init__(self, gin_channels: int):
        super().__init__()
        self.cond = torch.nn.Conv1d(gin_channels, 8, 1)
        self.out = torch.nn.Linear(4, 4)


class _DummyGenerator(torch.nn.Module):
    def __init__(self, speakers: int, gin_channels: int):
        super().__init__()
        self.proj = torch.nn.Linear(4, 4)
        self.dec = _DummyDecoder(gin_channels)
        self.flow = _DummyCondBlock(gin_channels)
        self.emb_g = torch.nn.Embedding(speakers, gin_channels)


class PretrainedSpeakerEmbeddingTests(unittest.TestCase):
    def _trainer(self):
        return Trainer.__new__(Trainer)

    def test_load_pretrained_keeps_fresh_emb_g_and_loads_other_weights(self):
        trainer = self._trainer()
        for pretrain_speakers, target_speakers in ((1260, 129), (109, 129), (129, 129)):
            with self.subTest(pretrain_speakers=pretrain_speakers, target_speakers=target_speakers):
                torch.manual_seed(1)
                pretrained = _DummyGenerator(pretrain_speakers, 16)
                with torch.no_grad():
                    pretrained.proj.weight.fill_(2.5)
                    pretrained.proj.bias.fill_(-1.25)
                    pretrained.emb_g.weight.fill_(9.0)

                torch.manual_seed(2)
                target = _DummyGenerator(target_speakers, 16)
                fresh_emb = target.emb_g.weight.detach().clone()

                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "pretrained_G.pth"
                    torch.save({"model": pretrained.state_dict()}, path)
                    trainer.load_pretrained(target, str(path), "G", match_speakers=True)

                self.assertTrue(torch.equal(target.proj.weight, pretrained.proj.weight))
                self.assertTrue(torch.equal(target.proj.bias, pretrained.proj.bias))
                self.assertTrue(torch.equal(target.emb_g.weight, fresh_emb))
                self.assertFalse(torch.allclose(target.emb_g.weight, torch.full_like(fresh_emb, 9.0)))

    def test_load_pretrained_single_speaker_uses_norm_matched_pretrained_mean(self):
        trainer = self._trainer()
        torch.manual_seed(7)
        pretrained = _DummyGenerator(129, 16)
        with torch.no_grad():
            # Give pretrained speakers a clear non-zero centroid and varied norms.
            base = torch.randn(129, 16) + 0.5
            scales = torch.linspace(12.0, 20.0, 129).unsqueeze(1)
            pretrained.emb_g.weight.copy_(base / base.norm(dim=1, keepdim=True) * scales)

        torch.manual_seed(8)
        target = _DummyGenerator(1, 16)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pretrained_G.pth"
            torch.save({"model": pretrained.state_dict()}, path)
            trainer.load_pretrained(target, str(path), "G", match_speakers=True)

        saved = pretrained.emb_g.weight.detach().float()
        expected_dir = saved.mean(dim=0, keepdim=True)
        expected_dir = expected_dir / expected_dir.norm(dim=1, keepdim=True)
        expected_norm = saved.norm(dim=1).median().item()
        actual = target.emb_g.weight.detach().float()
        self.assertAlmostEqual(actual.norm().item(), expected_norm, places=4)
        cos = torch.nn.functional.cosine_similarity(actual, expected_dir).item()
        self.assertAlmostEqual(cos, 1.0, places=5)

    def test_load_pretrained_single_speaker_falls_back_to_fresh_on_zero_mean(self):
        trainer = self._trainer()
        pretrained = _DummyGenerator(2, 16)
        with torch.no_grad():
            row = torch.ones(16)
            pretrained.emb_g.weight[0].copy_(row)
            pretrained.emb_g.weight[1].copy_(-row)

        torch.manual_seed(9)
        target = _DummyGenerator(1, 16)
        fresh_emb = target.emb_g.weight.detach().clone()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pretrained_zero_mean_G.pth"
            torch.save({"model": pretrained.state_dict()}, path)
            trainer.load_pretrained(target, str(path), "G", match_speakers=True)

        self.assertTrue(torch.equal(target.emb_g.weight, fresh_emb))

    def test_load_pretrained_rejects_mismatched_gin_channels(self):
        trainer = self._trainer()
        pretrained = _DummyGenerator(1260, 32)
        target = _DummyGenerator(129, 16)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad_G.pth"
            torch.save({"model": pretrained.state_dict()}, path)
            with self.assertRaises(SystemExit):
                trainer.load_pretrained(target, str(path), "G", match_speakers=True)

    def test_speaker_cond_lr_multiplier_schedule(self):
        self.assertEqual(speaker_cond_lr_multiplier(0, None), 1.0)
        self.assertAlmostEqual(speaker_cond_lr_multiplier(0, "cond"), SPEAKER_COND_BOOST_MAX)
        self.assertAlmostEqual(speaker_cond_lr_multiplier(0, "emb"), SPEAKER_COND_BOOST_MAX)
        mid = SPEAKER_COND_BOOST_STEPS // 2
        self.assertAlmostEqual(
            speaker_cond_lr_multiplier(mid, "cond"),
            0.5 * (SPEAKER_COND_BOOST_MAX + 1.0),
        )
        self.assertAlmostEqual(
            speaker_cond_lr_multiplier(mid, "emb"),
            0.5 * (SPEAKER_COND_BOOST_MAX + SPEAKER_EMB_BOOST_MIN),
        )
        self.assertAlmostEqual(speaker_cond_lr_multiplier(SPEAKER_COND_BOOST_STEPS, "cond"), 1.0)
        self.assertAlmostEqual(
            speaker_cond_lr_multiplier(SPEAKER_COND_BOOST_STEPS, "emb"),
            SPEAKER_EMB_BOOST_MIN,
        )
        self.assertAlmostEqual(
            speaker_cond_lr_multiplier(SPEAKER_COND_BOOST_STEPS * 5, "cond"), 1.0
        )
        self.assertAlmostEqual(
            speaker_cond_lr_multiplier(SPEAKER_COND_BOOST_STEPS * 5, "emb"),
            SPEAKER_EMB_BOOST_MIN,
        )

        # Convert Pretrain keeps cond_layer at 1x and boosts emb_g gently from 5x to 3x.
        self.assertEqual(speaker_cond_lr_multiplier(0, None, convert_pretrain=True), 1.0)
        for step in (0, mid, SPEAKER_COND_BOOST_STEPS, SPEAKER_COND_BOOST_STEPS * 5):
            self.assertAlmostEqual(
                speaker_cond_lr_multiplier(step, "cond", convert_pretrain=True), 1.0
            )
        self.assertAlmostEqual(
            speaker_cond_lr_multiplier(0, "emb", convert_pretrain=True),
            CONVERT_PRETRAIN_EMB_BOOST_MAX,
        )
        self.assertAlmostEqual(
            speaker_cond_lr_multiplier(mid, "emb", convert_pretrain=True),
            0.5 * (CONVERT_PRETRAIN_EMB_BOOST_MAX + SPEAKER_EMB_BOOST_MIN),
        )
        self.assertAlmostEqual(
            speaker_cond_lr_multiplier(SPEAKER_COND_BOOST_STEPS, "emb", convert_pretrain=True),
            SPEAKER_EMB_BOOST_MIN,
        )
        self.assertAlmostEqual(
            speaker_cond_lr_multiplier(SPEAKER_COND_BOOST_STEPS * 5, "emb", convert_pretrain=True),
            SPEAKER_EMB_BOOST_MIN,
        )

    def test_split_speaker_cond_groups_and_legacy_2_to_4_migration_roundtrip(self):
        torch.manual_seed(0)
        model = _DummyGenerator(16, 8)
        legacy_groups = build_optimizer_param_groups(model, split_speaker_cond=False)
        self.assertEqual(len(legacy_groups), 2)
        self.assertTrue(all("lr_role" not in g for g in legacy_groups))

        # Take one real step with the legacy 2-group optimizer so every parameter has AdamW state.
        legacy_opt = torch.optim.AdamW(legacy_groups, lr=1e-4)
        loss = (
            model.proj.weight.sum()
            + model.proj.bias.sum()
            + model.dec.cond.weight.sum()
            + model.dec.cond.bias.sum()
            + model.dec.out.weight.sum()
            + model.dec.out.bias.sum()
            + model.flow.cond_layer.weight.sum()
            + model.flow.cond_layer.bias.sum()
            + model.flow.proj.weight.sum()
            + model.flow.proj.bias.sum()
            + model.emb_g.weight.sum()
        )
        loss.backward()
        legacy_opt.step()
        saved_emb_avg = legacy_opt.state[model.emb_g.weight]["exp_avg"].clone()
        saved_cond_avg = legacy_opt.state[model.dec.cond.weight]["exp_avg"].clone()

        scaler = torch.amp.GradScaler(enabled=False)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_2g = str(Path(tmp) / "G_2g.pth")
            save_checkpoint(model, legacy_opt, 1e-4, 1, ckpt_2g, scaler, extra={"step": 2000})

            new_groups = build_optimizer_param_groups(model, split_speaker_cond=True)
            self.assertEqual([g.get("lr_role") for g in new_groups], [None, None, "cond", "emb"])
            self.assertEqual(new_groups[3]["weight_decay"], 0.0)
            new_opt = torch.optim.AdamW(new_groups, lr=1e-4)

            load_checkpoint(ckpt_2g, model, new_opt)
            self.assertEqual(
                [g.get("lr_role") for g in new_opt.param_groups], [None, None, "cond", "emb"]
            )
            self.assertEqual(new_opt.param_groups[3]["weight_decay"], 0.0)
            self.assertTrue(torch.equal(new_opt.state[model.emb_g.weight]["exp_avg"], saved_emb_avg))
            self.assertTrue(torch.equal(new_opt.state[model.dec.cond.weight]["exp_avg"], saved_cond_avg))

            # Roundtrip save & reload of the 4-group checkpoint itself.
            ckpt_4g = str(Path(tmp) / "G_4g.pth")
            save_checkpoint(model, new_opt, 1e-4, 1, ckpt_4g, scaler, extra={"step": 2001})
            reloaded_opt = torch.optim.AdamW(
                build_optimizer_param_groups(model, split_speaker_cond=True), lr=1e-4
            )
            load_checkpoint(ckpt_4g, model, reloaded_opt)
            self.assertEqual(
                [g.get("lr_role") for g in reloaded_opt.param_groups],
                [None, None, "cond", "emb"],
            )
            self.assertTrue(
                torch.equal(reloaded_opt.state[model.emb_g.weight]["exp_avg"], saved_emb_avg)
            )

    def test_speaker_cond_lr_boost_cli_opt_in(self):
        import core

        for flags in ([], ["--speaker-cond-lr-boost"]):
            with patch("core.subprocess.run") as run:
                run.return_value.returncode = 0
                result = CliRunner().invoke(
                    core.cli,
                    [
                        "train",
                        "--model-name",
                        "spk_boost_test",
                        "--sample-rate",
                        "40000",
                        *flags,
                    ],
                )
                self.assertEqual(result.exit_code, 0, result.output)
                args = parse_arguments(run.call_args.args[0][2:])
                self.assertEqual(args.speaker_cond_lr_boost, bool(flags))

    def test_speaker_cond_lr_boost_webui_opt_in(self):
        import gradio as gr
        from tabs.train.rvc import rvc_train_tab

        with gr.Blocks(analytics_enabled=False) as ui:
            rvc_train_tab()
        callback = next(fn for fn in ui.fns.values() if fn.name == "start_training")
        values = {c.label: c.value for c in callback.inputs}
        self.assertFalse(values["Speaker Conditioning LR Boost"])

        values["GPU Number"] = "0"
        with patch("core.start_training", return_value="Started") as start:
            callback.fn(*(values[c.label] for c in callback.inputs))
        args = parse_arguments(start.call_args.args[0][2:])
        self.assertFalse(args.speaker_cond_lr_boost)

        values["Speaker Conditioning LR Boost"] = True
        with patch("core.start_training", return_value="Started") as start:
            callback.fn(*(values[c.label] for c in callback.inputs))
        args = parse_arguments(start.call_args.args[0][2:])
        self.assertTrue(args.speaker_cond_lr_boost)

    def test_trainer_build_models_gates_speaker_cond_lr_boost(self):
        base_cfg = json.loads(Path("rvc/configs/40000.json").read_text())
        cases = (
            (4, False, [None, None]),
            (4, True, [None, None, "cond", "emb"]),
            (1, True, [None, None]),
        )
        for speakers, enabled, expected_roles in cases:
            with self.subTest(speakers=speakers, enabled=enabled), tempfile.TemporaryDirectory() as tmp:
                cfg = HParams(**json.loads(json.dumps(base_cfg)))
                cfg.model.hidden_channels = cfg.model.inter_channels = 8
                cfg.model.filter_channels = 16
                cfg.model.upsample_initial_channel = 32
                cfg.model.n_layers = 1
                (Path(tmp) / "model_info.json").write_text(
                    json.dumps({"speakers_id": speakers}), encoding="utf-8"
                )
                argv = [
                    "--model-name",
                    "spk_boost_test",
                    "--sample-rate",
                    "40000",
                    "--gpus",
                    "0",
                    "--total-steps",
                    "5",
                    "--save-every-steps",
                    "5",
                    "--batch-size",
                    "1",
                ]
                if enabled:
                    argv.append("--speaker-cond-lr-boost")
                args = parse_arguments(argv)
                args.experiment_dir = Path(tmp)
                trainer = Trainer(0, 1, args, cfg, torch.device("cpu"))
                trainer.build_models(None)
                roles = [group.get("lr_role") for group in trainer.optim_g.param_groups]
                self.assertEqual(roles, expected_roles)
                if "emb" in expected_roles:
                    self.assertEqual(trainer.optim_g.param_groups[-1]["weight_decay"], 0.0)

    def test_convert_pretrain_speaker_cond_lr_keeps_cond_at_1x_and_boosts_emb(self):
        cfg = HParams(**json.loads(Path("rvc/configs/32000.json").read_text()))
        cfg.model.hidden_channels = cfg.model.inter_channels = 8
        cfg.model.filter_channels = 16
        cfg.model.upsample_initial_channel = 32
        cfg.model.n_layers = 1
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "model_info.json").write_text(
                json.dumps({"speakers_id": 8}), encoding="utf-8"
            )
            args = parse_arguments(
                [
                    "--model-name",
                    "spk_convert_test",
                    "--sample-rate",
                    "32000",
                    "--gpus",
                    "0",
                    "--total-steps",
                    "5",
                    "--save-every-steps",
                    "5",
                    "--batch-size",
                    "1",
                    "--convert-pretrain",
                    "--default-pretrained",
                    "--speaker-cond-lr-boost",
                ]
            )
            args.experiment_dir = Path(tmp)
            trainer = Trainer(0, 1, args, cfg, torch.device("cpu"))
            trainer.build_models(None)
            for opt in (trainer.optim_g, trainer.optim_d):
                for group in opt.param_groups:
                    group.setdefault("initial_lr", group["lr"])
            trainer.global_step = 0
            trainer.set_learning_rate(epoch=1)
            groups = {g.get("lr_role"): g for g in trainer.optim_g.param_groups}
            base_lr = cfg.train.learning_rate
            self.assertAlmostEqual(groups["cond"]["lr"], base_lr, places=10)
            self.assertAlmostEqual(
                groups["emb"]["lr"], base_lr * CONVERT_PRETRAIN_EMB_BOOST_MAX, places=10
            )
            self.assertEqual(groups["emb"]["weight_decay"], 0.0)

            trainer.global_step = SPEAKER_COND_BOOST_STEPS
            trainer.set_learning_rate(epoch=1)
            self.assertAlmostEqual(groups["cond"]["lr"], base_lr, places=10)
            self.assertAlmostEqual(
                groups["emb"]["lr"], base_lr * SPEAKER_EMB_BOOST_MIN, places=10
            )


if __name__ == "__main__":
    unittest.main()
