"""Evaluate every saved ECHO-AV seed using the shared validation thresholds."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from model.cwc import decode, scores
from data import Split
from metrics import evaluate
from model import EchoAV


def evaluate_seed(data, checkpoint, seed, tau_v, tau, device, output):
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (ck["dataset"], ck["seed"], ck["vocab"], ck["dim"]) != (
            data.dataset, seed, data.names, data.dim):
        raise ValueError(f"Checkpoint and feature split disagree: {checkpoint}")
    model = EchoAV(data.dataset, data.dim).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    name, q = scores(model, data, ck["stats"], tau_v)
    pred = decode(name, q, data.valid, data.bg, tau)

    # Multiple AVE-OV annotations of one video must share the prediction.
    if data.row_class is not None:
        _, first, inv = np.unique(data.ids, return_index=True, return_inverse=True)
        np.testing.assert_array_equal(pred[first][inv], pred)
        np.testing.assert_array_equal(name[first][inv], name)
    metrics, rows = evaluate(name, pred == name[:, None], data)
    extra = {} if data.row_class is None else {"cls_name": data.row_class}
    np.savez_compressed(output / f"seed{seed}.npz", name=name, pred=pred, trace=q,
                        tau_v=tau_v, tau=tau, vid=data.ids, vocab=data.names + ["other"],
                        lengths=data.lengths, scores=rows, **extra)
    print(f"Seed {seed}  epoch {ck['epoch']}  Total Avg {100*metrics['total'][3]:.3f}")
    return dict(seed=seed, epoch=ck["epoch"], metrics=metrics)


def summarize(results):
    mean, std = {}, {}
    for key in ("seen", "unseen", "total", "hm"):
        values = np.array([row["metrics"][key] for row in results])
        mean[key] = values.mean(axis=0).tolist()
        if len(results) > 1:
            std[key] = values.std(axis=0, ddof=1).tolist()
    print("               Acc    Seg-F1    Eve-F1       Avg")
    for key in ("seen", "unseen", "total"):
        print(f"{key:9s}" + "".join(f"{100*x:10.3f}" for x in mean[key]))
    print(f"HM {100*mean['hm']:.3f}")
    if std:
        print(f"Total Avg sample SD {100*std['total'][3]:.3f}")
    return mean, std or None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Directory containing cwc.json")
    parser.add_argument("--probe", type=Path, required=True, help="ImageBind cache directory")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    cfg = json.loads((args.run / "cwc.json").read_text(encoding="utf-8"))
    device = torch.device(args.device)
    data = Split(cfg["dataset"], args.split, device, args.probe)
    if args.split == "test" and set(cfg["fit_ids"]).intersection(data.ids):
        raise ValueError("Fitting and test videos overlap")
    tau_v, tau = cfg["tau_v"], cfg["tau"]
    output = args.run / args.split
    output.mkdir(exist_ok=True)
    print(f"{data.dataset} {args.split}  vote threshold {tau_v}  CWC threshold {tau}")
    results = [evaluate_seed(data, args.run / f"seed{s}" / "best.pt", s, tau_v, tau, device, output)
               for s in cfg["seeds"]]
    mean, std = summarize(results)
    report = dict(dataset=data.dataset, split=data.split, tau_v=tau_v, tau=tau, seeds=results,
                  columns=["Acc", "Seg-F1", "Eve-F1", "Avg"], mean=mean, sample_sd=std)
    (output / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
