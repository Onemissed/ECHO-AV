"""Load frozen ImageBind features, text banks and aligned annotation rows."""
from pathlib import Path

import numpy as np
import torch

from .splits import AVE, BENCH, DATASETS, SPLITS, UNAV, check_split


def read(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def features(probe, dataset, split):
    if dataset not in DATASETS or split not in SPLITS:
        raise ValueError((dataset, split))
    prefix = "" if dataset == BENCH else dataset.replace("-", "_") + "_"
    suffix = "val_win" if dataset == BENCH and split == "val" else split
    raw = read(probe / f"{prefix}feats_{suffix}.pt")
    if dataset == BENCH and split == "test" and raw["audio_mode"] != "window":
        # The base test archive uses repeated audio. Align the two-second audio cache.
        audio = read(probe / "feats_test_audiowindow.pt")
        for key in ("vid", "categories", "bg_id", "split"):
            if raw[key] != audio[key]:
                raise ValueError(f"Misaligned test audio: {key}")
        for key in ("category_label", "avc_label", "full_label"):
            if not torch.equal(raw[key], audio[key]):
                raise ValueError(f"Misaligned test audio: {key}")
        raw.update(ib_a=audio["ib_a"], audio_mode=audio["audio_mode"])
    if raw["split"] != split or raw["audio_mode"] != "window":
        raise ValueError("Expected the requested split and two-second audio windows")
    bank = read(probe / f"{prefix}text_feats.pt")
    if dataset == UNAV and raw.get("run_id") != bank.get("run_id"):
        raise ValueError("OV-UnAV feature and text extraction IDs differ")
    if dataset == AVE and raw.get("extraction") != bank.get("extraction"):
        raise ValueError("AVE-OV feature and text extraction settings differ")
    if dataset != BENCH:
        check_split(raw, dataset, split)
    return raw, bank


class Split:
    """Cache one split on the selected device. Evaluation keeps labels on CPU."""

    def __init__(self, dataset, split, device, probe):
        raw, bank = features(Path(probe), dataset, split)
        self.dataset, self.split = dataset, split
        self.ids = list(raw["vid"])
        self.names = list(raw["categories"][:-1])
        self.bg = len(self.names)
        if raw["categories"][-1] != "other" or raw["bg_id"] != self.bg:
            raise ValueError("Expected a final 'other' class")
        if len(set(self.names)) != self.bg:
            raise ValueError("Duplicate class names")
        # Index by name separately on each split. Training must never use unseen columns.
        idx = [bank["fg_categories"].index(c) for c in self.names]
        self.text = tuple(bank["schemes"]["ensemble|" + k][idx].float().to(device)
                          for k in ("audio", "vision"))
        a, v = raw["ib_a"], raw["ib_v"]
        if a.shape != v.shape or a.ndim != 3 or len(a) != len(self.ids):
            raise ValueError("Misaligned audio, video and row IDs")
        self.dim = a.size(-1)
        n, t = a.shape[:2]
        if any(x.shape != (self.bg, self.dim) for x in self.text):
            raise ValueError("Text bank does not match feature dimensions")

        mask = (torch.ones(n, t, dtype=torch.bool) if dataset == BENCH
                else raw["valid_mask"].bool())
        if mask.shape != (n, t):
            raise ValueError("Expected valid_mask [N,T]")
        self.valid = mask.numpy()
        self.lengths = self.valid.sum(1)
        if (self.lengths == 0).any() or not np.array_equal(
                self.valid, np.arange(t)[None, :] < self.lengths[:, None]):
            raise ValueError("Expected non-empty valid prefixes")
        if "lengths" in raw and not np.array_equal(raw["lengths"].numpy(), self.lengths):
            raise ValueError("Inconsistent valid lengths")
        groups = raw["cls_type"]
        if len(groups) != n or set(groups) - {"close", "open"}:
            raise ValueError("Expected one close/open tag per row")
        self.seen = np.asarray(groups) == "close"
        if split == "train" and not self.seen.all():
            raise ValueError("Training data contains unseen examples")
        self.category = raw["category_label"].long().numpy()
        self.active = raw["avc_label"].bool().numpy()
        if self.category.shape != (n,) or self.active.shape != (n, t):
            raise ValueError("Expected category_label [N] and avc_label [N,T]")
        if (self.category < 0).any() or (self.category > self.bg).any():
            raise ValueError("Category index outside the split vocabulary")
        if (self.active & ~self.valid).any() or not np.array_equal(
                self.category == self.bg, ~self.active.any(1)):
            raise ValueError("Inconsistent foreground labels")
        truth = np.where(self.active, self.category[:, None], self.bg)
        if not np.array_equal(truth[self.valid], raw["full_label"].numpy()[self.valid]):
            raise ValueError("Inconsistent per-second labels")
        self.row_class = list(raw["cls_name"]) if dataset == AVE else None
        self.inputs = (a.to(device), v.to(device))
        if dataset != BENCH:
            self.inputs += (mask.to(device),)
        if split == "train":
            self.labels = (raw["category_label"].long().to(device),
                           raw["avc_label"].float().to(device))

    def __len__(self):
        return len(self.ids)
