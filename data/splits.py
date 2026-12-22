"""Reconstruct the two paper splits in CSV order. Each row is one annotation."""
import csv
import json
import math
from pathlib import Path

import torch


BENCH, UNAV, AVE = DATASETS = ("OV-AVEBench", "OV-UnAV", "AVE-OV")
SPLITS = ("train", "val", "test")
SPLIT_DIR = Path(__file__).resolve().parents[1] / "data_split"


def paper_rows(dataset):
    if dataset not in (UNAV, AVE):
        raise ValueError("OV-AVEBench uses its original annotations")
    with (SPLIT_DIR / f"{dataset}_splits.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if dataset == AVE:
        groups = {r["cls_name"]: r["category_group"] for r in rows}
        names = sorted(groups, key=lambda c: (groups[c] == "unseen", c.casefold()))
    else:
        by_id = {int(r["unav100_label_id"]): r["event_label"] for r in rows}
        names = [by_id[i] for i in sorted(by_id)]
        groups = {r["event_label"]: r["category_group"] for r in rows}
    return rows, names, [c for c in names if groups[c] == "seen"]


def annotations(rows, split, names):
    """Build labels for a single split, respecting partial final seconds."""
    n, bg = len(rows), len(names)
    if "segments_s" in rows[0]:
        duration = [min(float(r["annotation_duration_s"]), float(r["video_duration_s"]))
                    for r in rows]
        lengths = torch.tensor([math.ceil(d) for d in duration])
        labels = [r["event_label"] for r in rows]
        active = torch.zeros((n, int(lengths.max())), dtype=torch.bool)
        for i, row in enumerate(rows):
            for start, stop in json.loads(row["segments_s"]):
                stop = min(stop, duration[i])
                if start < stop:
                    active[i, max(0, math.floor(start)):math.ceil(stop)] = True
    else:
        labels = [r["cls_name"] for r in rows]
        lengths = torch.full((n,), 10)
        active = torch.tensor([json.loads(r["label"]) for r in rows], dtype=torch.bool)
    category = torch.tensor([names.index(c) for c in labels])
    category[~active.any(1)] = bg
    return dict(split=split, vid=[r["video_id"] for r in rows], cls_name=labels,
                cls_type=[r["cls_type"] for r in rows] if "cls_type" in rows[0] else
                         ["close" if r["category_group"] == "seen" else "open" for r in rows],
                categories=names + ["other"], bg_id=bg, lengths=lengths,
                valid_mask=torch.arange(active.size(1))[None, :] < lengths[:, None],
                avc_label=active.float(), category_label=category,
                full_label=torch.where(active, category[:, None], bg))


def check_split(raw, dataset, split):
    rows, all_names, seen = paper_rows(dataset)
    expected = annotations([r for r in rows if r["split"] == split], split,
                           seen if split == "train" else all_names)
    for key, value in expected.items():
        if key == "cls_name" and dataset == UNAV and key not in raw:
            continue  # The original UnAV cache stores the integer category only.
        equal = torch.equal(raw[key], value) if torch.is_tensor(value) else raw[key] == value
        if not equal:
            raise ValueError(f"{dataset} {split} cache disagrees with split CSV at {key}")
