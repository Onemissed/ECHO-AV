"""Small CPU checks that require no videos, model weights or feature caches."""
import unittest

import numpy as np
import torch

from data import AVE, UNAV
from data.splits import SPLITS, annotations, paper_rows
from model import EchoAV, Evidence
from model.cwc import decode, protect_runs
from model.jso import separation_target


class EchoAVTest(unittest.TestCase):
    def test_splits(self):
        for ds, sizes, classes in [(AVE, [2618, 365, 376], (20, 28)),
                                   (UNAV, [3623, 1372, 1429], (66, 100))]:
            rows, names, seen = paper_rows(ds)
            self.assertEqual((len(seen), len(names)), classes)
            previous = set()
            for split, n in zip(SPLITS, sizes):
                group = [r for r in rows if r["split"] == split]
                ann = annotations(group, split, seen if split == "train" else names)
                self.assertEqual(len(ann["vid"]), n)
                self.assertTrue(previous.isdisjoint(ann["vid"]))
                previous.update(ann["vid"])
                self.assertFalse((ann["avc_label"].bool() & ~ann["valid_mask"]).any())
                if ds == AVE and split == "test":
                    self.assertEqual(len(set(ann["vid"])), 371)

    def test_background_rival_and_backward(self):
        torch.manual_seed(123)
        valid = torch.tensor([[True, True, True], [True, True, False]])
        y = torch.tensor([0, 2])
        active = torch.tensor([[1., 0., 1.], [0., 0., 0.]])
        z = torch.tensor([[[0., 1.]] * 3, [[0., 1.], [0., 1.], [9., 0.]]])
        chosen = separation_target(z, torch.zeros(2, 3), valid, y)
        self.assertEqual(chosen.tolist(), [0, 1])

        model = EchoAV(UNAV, dim=16)
        audio, video = torch.randn(2, 2, 3, 16)
        text = torch.randn(2, 2, 16)
        loss = model(audio, video, text, valid, labels=(y, active))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for param in model.parameters():
            self.assertIsNotNone(param.grad)
            self.assertTrue(torch.isfinite(param.grad).all())

    def test_guard(self):
        valid = torch.tensor([[True] * 5 + [False]])
        for sign in (1, -1):  # one-second gap and one-second event
            u = sign * torch.tensor([[1., 1., -1., 1., 1., 0.]])
            base = sign * torch.ones_like(u)
            z = u[..., None]
            e = Evidence(z, u, valid, z, z, z, z)
            q = protect_runs(e, u, base, tau_v=0.)
            self.assertTrue(torch.equal(q.sign(), u.sign()))
            # The score dip alone should not overwrite the window decision.
            flat = torch.ones_like(z)
            q = protect_runs(e._replace(a=flat, v=flat), u, base, tau_v=0.)
            self.assertEqual(q[0, 2].sign().item(), sign)

    def test_threshold_and_padding(self):
        score = np.array([[0., 0.1, 0.5]])
        valid = np.array([[True, True, False]])
        pred = decode(np.array([1]), score, valid, bg=3, tau=0.)
        np.testing.assert_array_equal(pred, [[3, 1, -1]])


if __name__ == "__main__":
    unittest.main()
