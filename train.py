"""Train ECHO-AV on frozen features, select weights and calibrate CWC on validation."""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

from model.cwc import batches, scores
from data import AVE, BENCH, DATASETS, Split
from model.jso import TEMPERATURE
from metrics import evaluate, per_video
from model import EchoAV


@torch.inference_mode()
def select_threshold(model, data):
    """Reference point vote, only for epoch selection and the four CWC statistics."""
    pairs = [(e.z.cpu().numpy(), e.g.cpu().numpy()) for e in batches(model, data)]
    z, g = (np.concatenate(xs) for xs in zip(*pairs))
    valid = data.valid
    if not np.isfinite(z[valid]).all() or not np.isfinite(g[valid]).all():
        raise FloatingPointError("Non-finite validation evidence")

    # Population moments over all valid validation seconds.
    gs = [float(g[valid].mean()), float(g[valid].std())]
    h = (g - gs[0]) / (gs[1] + 1e-8)
    logits = np.where(valid, h / 0.5, -np.inf)
    weights = np.exp(logits - logits.max(1, keepdims=True))
    weights /= weights.sum(1, keepdims=True)
    name = (weights[:, :, None] * z).sum(1).argmax(1)
    track = np.take_along_axis(z, name[:, None, None], axis=2)[:, :, 0]
    ss = [float(track[valid].mean()), float(track[valid].std())]
    u = (track - ss[0]) / (ss[1] + 1e-8)

    # Maximize HM at each epoch. Ascending thresholds break ties toward lower tau.
    best = None
    lower = -4.0 if data.dataset == AVE else -1.0
    for tau in np.arange(lower, 0.501, 0.125):
        result, _ = evaluate(name, (u > tau) & valid, data)
        if best is None or result["hm"] > best["hm"]:
            best = result
            chosen = float(tau)
    return dict(g_stats=gs, s_stats=ss), chosen, best


def calibrate(val, tracks):
    """Maximize the mean development Avg across seeds, grouping rows by video ID."""
    if val.split != "val":
        raise ValueError("CWC calibration requires validation data")

    def development(vid):
        digest = hashlib.blake2b(str(vid).encode(), digest_size=4).digest()
        return int.from_bytes(digest, "big") % 10 < 7

    dev = np.array([development(vid) for vid in val.ids])
    if not dev.any():
        raise ValueError("Empty validation development fold")
    curve = []
    for tau in np.arange(-4., 0.501, 0.125):
        avg = [per_video((q > tau) & val.valid, val.active, val.lengths,
                         name == val.category)[:, 3] for name, q in tracks]
        value = (np.stack(avg) * 100)[:, dev].mean(1).mean()
        curve.append(dict(tau=float(tau), dev_avg_percent=float(value)))
    return dict(tau=max(curve, key=lambda p: p["dev_avg_percent"])["tau"],
                dev_rows=int(dev.sum()), curve=curve)


def batch_order(dataset, n, batch_size, generator):
    if dataset == BENCH:
        # Match the original DataLoader's two seed draws before random sampling.
        torch.empty((), dtype=torch.int64).random_()
        seed = torch.empty((), dtype=torch.int64).random_().item()
        generator = torch.Generator().manual_seed(seed)
    return torch.randperm(n, generator=generator)[:n // batch_size * batch_size]


def train_epoch(model, data, opt, params, generator, batch_size):
    model.train()
    order = batch_order(data.dataset, len(data), batch_size, generator)
    losses = []
    for idx in order.to(data.inputs[0].device).split(batch_size):
        audio, vision, *valid = (x.index_select(0, idx) for x in data.inputs)
        category, active = (x.index_select(0, idx) for x in data.labels)
        opt.zero_grad(set_to_none=True)
        loss = model(audio, vision, data.text, *valid, labels=(category, active))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        losses.append(loss.detach())
    return torch.stack(losses).mean().item()


def fit(train, val, args, seed, device, dest):
    dest.mkdir()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = EchoAV(train.dataset, train.dim).to(device)
    params = list(model.parameters())
    fused = True if device.type == "cuda" and train.dataset != BENCH else None
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.01, fused=fused)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    best_avg, history = -1, []
    for epoch in range(args.epochs + 1):
        row = dict(epoch=epoch)
        if epoch:
            row["lr"] = opt.param_groups[0]["lr"]
            row["loss"] = train_epoch(model, train, opt, params, gen, args.batch_size)
            schedule.step()
        stats, tau, metrics = select_threshold(model, val)
        row.update(stats=stats, point_tau=tau, val=metrics)
        history.append(row)
        avg = metrics["total"][3]
        if avg > best_avg:  # Also consider initialization. Keep the earliest tied epoch.
            best_avg, best_epoch = avg, epoch
            torch.save(dict(dataset=train.dataset, seed=seed, epoch=epoch, stats=stats,
                            model=model.state_dict(), vocab=val.names, dim=train.dim),
                       dest / "best.pt")
        print(f"seed {seed} epoch {epoch:02d}  val Avg {100*avg:.3f}"
              f"  HM {100*metrics['hm']:.3f}  best epoch {best_epoch}", flush=True)
    save_json(dest / "history.json", dict(best_epoch=best_epoch, history=history))
    return dest / "best.pt"


def validation_tracks(checkpoints, val, device, tau_v=None):
    model = EchoAV(val.dataset, val.dim).to(device)
    tracks = []
    for path in checkpoints:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
        tracks.append(scores(model, val, ck["stats"], tau_v))
    return tracks


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--probe", type=Path, required=True, help="ImageBind cache directory")
    parser.add_argument("--output", type=Path, help="New directory, default runs/<dataset>")
    parser.add_argument("--seeds", type=int, nargs="+", default=[123, 1, 2])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use positive epochs and batch size, and distinct seeds")
    device = torch.device(args.device)
    dest = args.output or Path("runs") / args.dataset
    if dest.exists():
        parser.error(f"Output already exists: {dest}. Choose a new --output directory.")
    train = Split(args.dataset, "train", device, args.probe)
    val = Split(args.dataset, "val", device, args.probe)
    if set(train.ids).intersection(val.ids) or not set(train.names).issubset(val.names):
        raise ValueError("Train/validation overlap or incompatible vocabularies")
    if len(train) < args.batch_size:
        parser.error("Batch size exceeds training set size")
    dest.mkdir(parents=True)
    print(args.dataset, torch.cuda.get_device_name(device) if device.type == "cuda" else device)
    paths = [fit(train, val, args, s, device, dest / f"seed{s}") for s in args.seeds]
    # Freeze the vote threshold before computing the guarded CWC tracks.
    vote = calibrate(val, validation_tracks(paths, val, device))
    tau_v = vote["tau"]
    final = calibrate(val, validation_tracks(paths, val, device, tau_v))
    save_json(dest / "cwc.json", dict(
        dataset=args.dataset, seeds=args.seeds, epochs=args.epochs, batch_size=args.batch_size,
        occupancy_temperature=TEMPERATURE[args.dataset], fit_ids=sorted(set(train.ids + val.ids)),
        tau_v=tau_v, vote_curve=vote["curve"], **final))
    print(f"Validation thresholds  vote {tau_v}  CWC {final['tau']}  saved to {dest / 'cwc.json'}")


if __name__ == "__main__":
    main()
