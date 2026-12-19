# ECHO-AV

Minimal PyTorch implementation of *Open-Vocabulary Audio-Visual Event Localization with Occupancy Supervision and Cross-Window Contrast*.

ECHO-AV trains two temporal adapters on frozen ImageBind-Huge features. At inference it selects one foreground class per video and predicts that class or `other` for each valid second. Multiple disjoint occurrences of the selected event are allowed.

| Paper component | Implementation |
| --- | --- |
| Gated temporal adapters and geometric fusion | [model.py](model.py) · `EchoAV` |
| Joint Separation and Occupancy (JSO) objective | [jso.py](jso.py) · `JSO.forward` |
| Signed Separation Loss | [jso.py](jso.py) · `JSO.signed_separation_loss` and `separation_terms` |
| Multiscale Occupancy Loss | [jso.py](jso.py) · `multiscale_occupancy_loss` |
| Cross-Window Contrast (CWC) decoder | [cwc.py](cwc.py) · `cwc`, `window_mean` and `decode` |

## Train and evaluate

The starting point is **precomputed ImageBind features and split annotations** in the [cache format below](#feature-cache). The repository contains no videos, split files, feature tensors or pretrained weights. The training and evaluation scripts run directly from this directory.

The reference environment uses Python 3.10, PyTorch 2.8.0 with CUDA 12.8, NumPy 2.2.6 and Numba 0.61.2. Install a PyTorch build for your device, then install the pinned dependencies.

```bash
python -m pip install -r requirements.txt
PROBE=/path/to/ImageBind-main/probe

python train.py --dataset OV-AVEBench --probe "$PROBE"
python evaluate.py --run runs/OV-AVEBench --probe "$PROBE"
```

Replace `OV-AVEBench` in both commands with `OV-UnAV` or `AVE-OV` for the other splits. Both scripts accept `--device cuda:0` or `--device cpu`. The loader places the active splits in device memory. Use a fresh output directory for each training run.

For a quick check on one dataset, run one epoch with one seed in a separate directory.

```bash
python train.py --dataset AVE-OV --probe "$PROBE" --seeds 123 --epochs 1 --output runs/check
python evaluate.py --run runs/check --probe "$PROBE" --split val
```

## Reproduction protocol

1. [Train](train.py) independent models for seeds 123, 1 and 2. Defaults are 30 epochs, batches of 64 with the remainder dropped, AdamW at 0.0001, cosine decay, weight decay 0.01 and gradient norm clipping at 1. JSO adds the feature anchor once.
2. Select a checkpoint per seed. At epochs 0–30, the reference vote computes four validation statistics. Choose the point threshold by validation HM in steps of 0.125 from −1 to 0.5 (−4 to 0.5 for AVE-OV). Keep the epoch with the highest validation Total Avg. Ties favor the lower threshold and the earlier epoch.
3. Freeze those checkpoints and retain their reference statistics. Training then fits **one CWC threshold per dataset** by maximizing mean Total Avg across seeds on the validation development fold, from −4 to 0.5 in steps of 0.125. A row belongs to this fold when the four-byte BLAKE2b digest of its UTF-8 video ID, read as a big-endian integer modulo 10, is below 7.
4. [Evaluate](evaluate.py) the seeds separately with the saved threshold. No fitting takes place on test videos. CWC uses the full video and compares each second's score to the threshold with strict `>`.

| Dataset | JSO (α, T, β) | Selected epochs (123, 1, 2) | CWC τ | Test Total Avg (%) |
| --- | --- | --- | --- | --- |
| OV-AVEBench | 0.05, 0.01, 0.75 | 4, 5, 4 | −0.250 | 65.828 ± 0.159 |
| OV-UnAV | 0.05, 0.01, 0.75 | 24, 18, 25 | −1.125 | 63.731 ± 0.271 |
| AVE-OV | 0.40, 0.04, 0.50 | 14, 20, 20 | −1.250 | 77.554 ± 0.537 |

These are reference results with the original feature caches and row order on an RTX 5090. Epochs and thresholds are learned during the run. Other features, splits, seeds or hardware can change the results.

### Outputs

- `seed*/best.pt` and `seed*/history.json` store the selected checkpoint and validation history. `cwc.json` stores the shared threshold, validation curve and training metadata.
- `test/metrics.json` contains per-seed scores, means and sample standard deviations. `test/seed*.npz` contains video IDs, vocabulary, valid lengths, selected classes, CWC scores, per-second predictions and per-row metrics. Use `--split val` to write validation outputs under `val/`.
- [Metrics](metrics.py) give each annotation row equal weight. Avg averages accuracy, segment F1 and event F1. Both F1 scores include background and average over labels present in the prediction or truth. Events match at temporal IoU ≥ 0.5. HM is the harmonic mean of Seen Avg and Unseen Avg within a seed. Metric files store fractions and the console prints percentages.

## Feature cache

Pass the directory containing these files to `--probe`. In the table, `{split}` stands for `train`, `val` or `test`.

| Dataset | Feature files | Text bank | Rows (train / val / test) |
| --- | --- | --- | --- |
| OV-AVEBench | `feats_train.pt`, `feats_val_win.pt`, `feats_test.pt` | `text_feats.pt` | 13182 / 5798 / 5820 |
| OV-UnAV | `OV_UnAV_feats_{split}.pt` | `OV_UnAV_text_feats.pt` | 3623 / 1372 / 1429 |
| AVE-OV | `AVE_OV_feats_{split}.pt` | `AVE_OV_text_feats.pt` | 2618 / 365 / 376 |

For the original OV-AVEBench test cache with repeated audio, also supply `feats_test_audiowindow.pt`. [The loader](data.py) checks row alignment and uses its two-second audio features. A combined test cache with `audio_mode="window"` already contains both inputs.

Store each split as a dictionary with `torch.save`. Let N be its annotation count, L its padded length and C its foreground vocabulary size. Use the seen vocabulary for training and all foreground classes for validation and testing.

| Key | Contents |
| --- | --- |
| `split`, `audio_mode` | Split string and `"window"` |
| `ib_a`, `ib_v` | Audio and vision tensors [N, L, 1024], stored in float16 |
| `vid`, `cls_type` | Lists of video IDs and source class groups (`"close"` for seen, `"open"` for unseen), including background-only rows |
| `categories`, `bg_id` | Ordered foreground names followed by `"other"`, and its index C |
| `category_label` | Tensor [N] with one foreground index per row or C for all-background rows |
| `avc_label`, `full_label` | Tensors [N, L] with binary foreground flags and per-second class indices, respectively |
| `valid_mask` | Boolean [N, L] with a nonempty valid prefix for OV-UnAV and AVE-OV. OV-AVEBench uses all ten seconds |
| `cls_name` | AVE-OV source name per annotation. Keep repeated video IDs and identical video features |

Use one frame per second and a two-second audio window centered at that second's midpoint. Use the original split and class names. OV-UnAV retains single-class videos with up to 60 seconds and marks any positive overlap as foreground. AVE-OV keeps multiple annotations of the same video as separate rows. If present, `run_id` (OV-UnAV) or `extraction` (AVE-OV) must agree with the text bank.

The text bank contains `fg_categories` and a nested `schemes` dictionary with `ensemble|audio` and `ensemble|vision` tensors [number of foreground names, 1024]. For each name and modality, average the five ImageBind text embeddings below, then L2-normalize and store in float16. Replace `{}` with the class name. Background has no text embedding.

```text
Audio                             Vision
the sound of {}.                  a photo of {}.
an audio recording of {}.         a video frame of {}.
a sound clip of {}.               a photo showing {}.
the noise of {}.                  a picture of {}.
audio of {}.                      footage of {}.
```
