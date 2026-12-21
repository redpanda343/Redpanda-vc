import tempfile
import unittest
from pathlib import Path

import torch

from rvc.train.train import Trainer


class _DummyGenerator(torch.nn.Module):
    def __init__(self, speakers: int, gin_channels: int):
        super().__init__()
        self.proj = torch.nn.Linear(4, 4)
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

    def test_load_pretrained_rejects_mismatched_gin_channels(self):
        trainer = self._trainer()
        pretrained = _DummyGenerator(1260, 32)
        target = _DummyGenerator(129, 16)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad_G.pth"
            torch.save({"model": pretrained.state_dict()}, path)
            with self.assertRaises(SystemExit):
                trainer.load_pretrained(target, str(path), "G", match_speakers=True)


if __name__ == "__main__":
    unittest.main()
