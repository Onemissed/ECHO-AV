"""Per-second inputs to frozen ImageBind. Times are relative to the clip start."""
from functools import lru_cache

import av
import numpy as np
import torch
import torchaudio
from imagebind import data as ib
from torch.nn import functional as F
from torchvision import transforms

from .splits import AVE, BENCH

SR = 16000
CROP = transforms.Compose([
    transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(224),
    transforms.PILToTensor(),
])
NORMALIZE = transforms.Normalize((0.48145466, 0.4578275, 0.40821073),
                                 (0.26862954, 0.26130258, 0.27577711))


@lru_cache(maxsize=4)
def resample(rate):
    return torchaudio.transforms.Resample(rate, SR)


def windows(wav, count, bench=False):
    """Two seconds centered on each one-second interval, with reflected edges."""
    right = min(max(0, count * SR + SR // 2 - wav.size(1)), 3 * SR // 2)
    right = min(right, wav.size(1) - 1)
    padded = F.pad(wav, (SR // 2, right), mode="reflect")
    missing = (count + 1) * SR - padded.size(1)
    if missing > 0:
        padded = F.pad(padded, (0, missing))
    out = []
    for t in range(count):
        clip = padded[:, t * SR:(t + 2) * SR]
        # ImageBind subtracts a mean in place. Bench used overlapping views.
        # For the MP4 datasets, each window is isolated before normalization.
        if not bench:
            clip = clip.clone() if (t - 0.5) * SR < wav.size(1) else torch.zeros_like(clip)
        out.append(ib.waveform2melspec(clip, SR, 128, 204))
    return (torch.stack(out) + 4.268) / 9.138


def bench_inputs(root, row):
    base = root / row["split"]
    path = base / "video" / row["cls_name"] / row["video_id"]
    frames = sorted(p for p in path.iterdir() if p.is_file() and not p.name.startswith("."))
    if len(frames) != 10:
        raise ValueError(f"Expected ten frames at {path}")
    pixels = ib.load_and_transform_vision_data(frames, device="cpu")
    wav, rate = torchaudio.load(base / "audio" / row["cls_name"] / (row["video_id"] + ".wav"))
    if rate != SR:
        wav = torchaudio.functional.resample(wav, rate, SR)
    wav = F.pad(wav[:, :10 * SR], (0, max(0, 10 * SR - wav.size(1))))
    return pixels, windows(wav, 10, bench=True)


def mp4_inputs(path, row, count, ave):
    """Select the closest frame to each midpoint and align audio by timestamps."""
    frames, previous = [], None
    with av.open(str(path)) as f:
        v, a = f.streams.video[0], f.streams.audio[0]
        v.thread_count = a.thread_count = 1
        if a.format.name != "fltp":
            raise ValueError(f"Expected planar float audio in {path}")
        rate = a.rate
        target = count * rate if ave else round(rate * float(row["audio_duration_s"]))
        stop = target
        if ave and a.duration is not None:
            stop = min(stop, round(((a.start_time or 0) + a.duration) * a.time_base * rate))
        samples = np.zeros((a.channels, target), dtype=np.float32)
        last = 0
        for frame in f.decode(v, a):
            if isinstance(frame, av.AudioFrame):
                start = round(frame.time * rate)
                left, right = max(0, start), min(stop, start + frame.samples)
                if right > left:
                    samples[:, left:right] = frame.to_ndarray()[:, left-start:right-start]
                    last = max(last, right)
                continue
            while len(frames) < count and frame.time >= len(frames) + 0.5:
                center = len(frames) + 0.5
                nearest = frame
                if previous is not None and center - previous.time <= frame.time - center:
                    nearest = previous
                frames.append(CROP(nearest.to_image()))
            previous = frame
    if not ave and previous is not None and len(frames) == count - 1:
        frames.append(CROP(previous.to_image()))  # partial final second
    if len(frames) != count or last < rate:
        raise ValueError(f"Incomplete media at {path}")
    wav = torch.from_numpy(samples if ave else samples[:, :last]).mean(0, keepdim=True)
    if rate != SR:
        wav = resample(rate)(wav)
    return torch.stack(frames), windows(wav, count)


class Media(torch.utils.data.Dataset):
    def __init__(self, root, dataset, rows, lengths):
        self.root, self.dataset = root, dataset
        self.rows, self.lengths = rows, lengths

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        if self.dataset == BENCH:
            return bench_inputs(self.root, row)
        return mp4_inputs(self.root / row["relative_path"], row, self.lengths[i],
                          self.dataset == AVE)
