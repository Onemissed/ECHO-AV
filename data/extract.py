"""Build the frozen ImageBind inputs for ECHO-AV. Run as python -m data.extract."""
import argparse
import csv
import json
from pathlib import Path

import torch
from imagebind import data as ib
from imagebind.models.imagebind_model import imagebind_huge
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .media import Media, NORMALIZE
from .splits import BENCH, DATASETS, SPLITS, UNAV, annotations, paper_rows


PROMPTS = {
    "audio": ("the sound of {}.", "an audio recording of {}.", "a sound clip of {}.",
              "the noise of {}.", "audio of {}."),
    "vision": ("a photo of {}.", "a video frame of {}.", "a photo showing {}.",
               "a picture of {}.", "footage of {}."),
}


def bench_rows(meta):
    def categories(path):
        with (meta / path).open(encoding="utf-8-sig", newline="") as f:
            names = [r[0] for r in csv.reader(f) if r]
        if names[-1] != "other":
            raise ValueError("Expected a final background category")
        return names[:-1]

    labels = json.loads((meta / "released_ovavel_dataset_anno.json").read_text(encoding="utf-8"))
    with (meta / "ovave_dataset_meta.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["video_id"] = r["vid_name"]
        label = labels[r["video_id"]]["label"]
        r["label"] = label if isinstance(label, str) else json.dumps(label)
    return (rows, categories("ovave_total_close_open_categories.csv"),
            categories("ovave_train_close_categories.csv"))


def encoder(checkpoint, device):
    model = imagebind_huge(pretrained=False)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.eval().requires_grad_(False).to(device)


@torch.inference_mode()
def text_bank(model, names, device, bench):
    def encode(texts):
        result = []
        for i in range(0, len(texts), 256):
            tokens = ib.load_and_transform_text(texts[i:i+256], device=device)
            result.append(model({"text": tokens})["text"].cpu())
        return torch.cat(result)

    phrases = {k: [p.format(c) for c in names for p in templates]
               for k, templates in PROMPTS.items()}
    if bench:
        encoded = {k: encode(batch) for k, batch in phrases.items()}
    else:
        # Preserve the reference text batching for floating-point reproducibility.
        # Only the five foreground prompts per modality enter ECHO-AV.
        ordered = names + phrases["vision"][::5] + phrases["audio"][::5]
        ordered += phrases["vision"] + phrases["audio"]
        ordered += ["other", "background", "nothing happening", "silence", "an unrelated sound",
                    "a still scene with no event", "ambient noise", "no identifiable event"]
        unique = list(dict.fromkeys(ordered))
        lookup = dict(zip(unique, encode(unique)))
        encoded = {k: torch.stack([lookup[p] for p in batch]) for k, batch in phrases.items()}

    schemes = {}
    for k, values in encoded.items():
        vectors = values.view(len(names), len(PROMPTS[k]), -1).mean(1)
        schemes["ensemble|" + k] = F.normalize(vectors, dim=-1).half()
    return dict(fg_categories=names, schemes=schemes)


def batches(loader, seconds, unav):
    """Batch whole clips. Restart at each 96-video shard on OV-UnAV."""
    images, audio, count = [], [], 0
    for i, (v, a) in enumerate(loader, start=1):
        images.append(v)
        audio.append(a)
        count += len(v)
        if count >= seconds or (unav and i % 96 == 0) or i == len(loader):
            yield torch.cat(images), torch.cat(audio), [len(x) for x in images]
            images, audio, count = [], [], 0


@torch.inference_mode()
def encode_batch(model, pixels, mel, device, bench):
    # Pass [seconds,C,H,W] so the standard ImageBind code preserves the time axis.
    pixels = pixels.to(device)
    if not bench:
        pixels = NORMALIZE(pixels.float().div_(255))
    inputs = {"vision": pixels, "audio": mel.to(device)}
    with torch.autocast("cuda", dtype=torch.float16, enabled=not bench and device.type == "cuda"):
        out = model(inputs)
    if not all(torch.isfinite(x).all() for x in out.values()):
        out = model(inputs)
    if not all(torch.isfinite(x).all() for x in out.values()):
        raise FloatingPointError("Non-finite ImageBind output")
    return out["audio"].half().cpu(), out["vision"].half().cpu()


def extract_split(model, rows, names, args):
    split = rows[0]["split"]
    data = annotations(rows, split, names)
    data["audio_mode"] = "window"
    # Encode repeated videos once, then restore the annotation order.
    first, index = [], {}
    for i, vid in enumerate(data["vid"]):
        if vid not in index:
            index[vid] = len(first)
            first.append(i)
    inverse = torch.tensor([index[vid] for vid in data["vid"]])
    media = Media(args.root, args.dataset, [rows[i] for i in first], data["lengths"][first].tolist())
    loader = DataLoader(media, batch_size=None, num_workers=args.workers)
    shape = (len(media), data["valid_mask"].size(1), 1024)
    audio = torch.zeros(shape, dtype=torch.float16)
    vision = torch.zeros_like(audio)
    bench = args.dataset == BENCH
    seconds = args.batch_seconds or (80 if bench else 160)
    i = 0
    for v, a, sizes in batches(loader, seconds, args.dataset == UNAV):
        x, y = encode_batch(model, v, a, args.device, bench)
        start = 0
        for n in sizes:
            audio[i, :n], vision[i, :n] = x[start:start+n], y[start:start+n]
            start += n
            i += 1
            if i % 100 == 0 or i == len(media):
                print(f"{split}  {i}/{len(media)} videos", flush=True)
    data.update(ib_a=audio[inverse], ib_v=vision[inverse])
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--root", type=Path, required=True, help="Root of the media files")
    parser.add_argument("--meta", type=Path, help="OV-AVEBench metadata directory")
    parser.add_argument("--checkpoint", type=Path, required=True, help="imagebind_huge.pth")
    parser.add_argument("--probe", type=Path, required=True, help="Destination cache directory")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-seconds", type=int, help="Target seconds per forward pass")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--text-device", help="Optional separate device for the text bank")
    args = parser.parse_args()
    args.device = torch.device(args.device)
    bench = args.dataset == BENCH
    if bench and args.meta is None:
        parser.error("OV-AVEBench requires --meta")
    if args.workers < 0 or (args.batch_seconds is not None and args.batch_seconds < 1):
        parser.error("Use nonnegative workers and a positive batch size")
    rows, all_names, seen = bench_rows(args.meta) if bench else paper_rows(args.dataset)
    prefix = "" if bench else args.dataset.replace("-", "_") + "_"
    args.probe.mkdir(parents=True, exist_ok=True)
    bank = args.probe / f"{prefix}text_feats.pt"
    paths = {s: args.probe / (prefix + ("feats_val_win.pt" if bench and s == "val"
                                       else f"feats_{s}.pt")) for s in SPLITS}
    if any(p.exists() for p in (bank, *paths.values())):
        parser.error("Dataset cache already exists. Choose a fresh --probe directory.")
    text_device = torch.device(args.text_device) if args.text_device else args.device
    model = encoder(args.checkpoint, text_device)
    torch.save(text_bank(model, all_names, text_device, bench), bank)
    model.to(args.device)
    for s, path in paths.items():
        group = [r for r in rows if r["split"] == s]
        data = extract_split(model, group, seen if s == "train" else all_names, args)
        torch.save(data, path)
        del data


if __name__ == "__main__":
    main()
