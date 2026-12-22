# ECHO-AV

PyTorch implementation of *Open-Vocabulary Audio-Visual Event Localization with Occupancy Supervision and Cross-Window Contrast*.

ECHO-AV trains two gated temporal adapters on frozen ImageBind-Huge features. It chooses one foreground class per video and labels each valid second with that class or `other`. The event can stop and resume within the clip.

| Component | Source |
| --- | --- |
| Temporal adapters and audio-visual fusion | [model/echo_av.py](model/echo_av.py) |
| Joint Separation and Occupancy (JSO) | [model/jso.py](model/jso.py) |
| Cross-Window Contrast (CWC) with the local guard | [model/cwc.py](model/cwc.py) |
| Feature extraction, cache loading and labels | [data/](data/) |
| Training and validation calibration | [train.py](train.py) |
| Evaluation and per-video metrics | [evaluate.py](evaluate.py), [metrics.py](metrics.py) |

## Quick start

Run the commands from the repository root. The reference setup uses Python 3.10 and PyTorch 2.8.0 with CUDA 12.8. Install the PyTorch build for your device. The CPU checks cover the two CSV splits, gradient flow through JSO, gap and short-event protection, and threshold ties. They require no media or checkpoints.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

If you already have the [feature caches](#feature-files), set `PROBE` to their directory. Otherwise follow [Feature extraction](#feature-extraction) first. Each dataset trains independently.

```bash
PROBE=./features
for DS in OV-AVEBench OV-UnAV AVE-OV; do
    python train.py --dataset "$DS" --probe "$PROBE"
    python evaluate.py --run "runs/$DS" --probe "$PROBE" --split test
done
```

For a short run with one seed, use a separate output directory. This check only reads training and validation data.

```bash
python train.py --dataset AVE-OV --probe "$PROBE" --seeds 123 --epochs 1 --output runs/check
python evaluate.py --run runs/check --probe "$PROBE" --split val
```

Training requires a fresh output directory. It writes `seed*/best.pt`, `seed*/history.json` and `cwc.json`. Evaluation writes `<split>/metrics.json` and one `<split>/seed*.npz` per seed. The arrays include video IDs, vocabulary, lengths, class votes, CWC scores, per-second predictions and row metrics. A score equal to the threshold yields background. Padding has label `-1`. JSON metrics are fractions. The terminal prints percentages.

## Datasets

| Dataset | Seen / unseen classes | Train | Validation | Test | Split source |
| --- | ---: | ---: | ---: | ---: | --- |
| OV-AVEBench | 46 / 21 | 13,182 | 5,798 | 5,820 | Official OV-AVEBench metadata |
| OV-UnAV | 66 / 34 | 3,623 | 1,372 | 1,429 | [OV-UnAV_splits.csv](data_split/OV-UnAV_splits.csv) |
| AVE-OV | 20 / 8 | 2,618 | 365 | 376 | [AVE-OV_splits.csv](data_split/AVE-OV_splits.csv) |

Counts are annotation rows. The two CSVs define the splits used in the paper. Use the `split` column for partitioning and preserve row order. The loader checks cached labels and IDs against the CSVs. Obtain the source media and OV-AVEBench annotations separately from the dataset providers.

* **OV-UnAV** uses one distinct event class per UnAV-100 video. Each interval marks every second with positive overlap as foreground. The valid length is the ceiling of the smaller of the annotation and video durations.
* **AVE-OV** uses the ten entries in `label`. All-zero rows use `other`. Multiple rows for the same video share a prediction and receive separate scores. The 376 test rows cover 371 videos.
* **OV-AVEBench** uses the released ten frames and audio waveform per video. For background-only clips the source class determines the seen or unseen group.

## Feature extraction

This step is optional when caches are available. It requires the [ImageBind source](https://github.com/facebookresearch/ImageBind/tree/53680b02d7e37b19b124fa37bae4b6c98c38f5be) and [ImageBind-Huge checkpoint](https://dl.fbaipublicfiles.com/imagebind/imagebind_huge.pth). Follow the upstream terms for each dataset and pretrained model. Supply the path to the downloaded checkpoint in `CKPT`.

```bash
python -m pip install -r data/requirements.txt
git clone https://github.com/facebookresearch/ImageBind.git ../ImageBind
git -C ../ImageBind checkout 53680b02d7e37b19b124fa37bae4b6c98c38f5be
export PYTHONPATH="$(cd ../ImageBind && pwd):${PYTHONPATH:-}"
CKPT=/path/to/imagebind_huge.pth
PROBE=./features

python -m data.extract --dataset AVE-OV --root /path/to/ave_dataset \
    --checkpoint "$CKPT" --probe "$PROBE"
python -m data.extract --dataset OV-UnAV --root /path/to/UnAV100_dataset \
    --checkpoint "$CKPT" --probe "$PROBE"
python -m data.extract --dataset OV-AVEBench --root /path/to/ovave_dataset_preprocessed \
    --meta /path/to/meta_anno_files --checkpoint "$CKPT" --probe "$PROBE"
```

For AVE-OV and OV-UnAV, `--root` contains the CSV's `relative_path` entries, respectively `AVE/<id>.mp4` and `video/<id>.mp4`. For OV-AVEBench, each split under `--root` contains `audio/<class>/<id>.wav` and `video/<class>/<id>/`. The metadata directory contains `ovave_dataset_meta.csv`, `released_ovavel_dataset_anno.json`, `ovave_train_close_categories.csv` and `ovave_total_close_open_categories.csv`.

Extraction uses two-second windows centered on each second and separate five-prompt ensembles for audio and vision. It passes seconds as individual inputs to the standard ImageBind encoder. Each split is cached once. Reduce `--batch-seconds` or `--workers` if memory is limited.

The reference training and evaluation runs used an RTX 5090. The OV-AVEBench text bank matches extraction on an RTX 3090. The extractor defaults to one device. To reproduce that two-device setup, pass `--device cuda:0 --text-device cuda:1` for OV-AVEBench if those indices correspond to the 5090 and 3090, respectively. Changes to hardware, media decoding or batch sizes can affect rounding and the selected checkpoint.

### Feature files

| Dataset | Text bank | Training, validation and test caches |
| --- | --- | --- |
| OV-AVEBench | `text_feats.pt` | `feats_train.pt`, `feats_val_win.pt`, `feats_test.pt` |
| OV-UnAV | `OV_UnAV_text_feats.pt` | `OV_UnAV_feats_{train,val,test}.pt` |
| AVE-OV | `AVE_OV_text_feats.pt` | `AVE_OV_feats_{train,val,test}.pt` |

Each cache contains `ib_a` and `ib_v` with shape `[rows, seconds, 1024]`, the split vocabulary and aligned labels. The text bank stores `ensemble|audio` and `ensemble|vision` under `schemes`. Training indexes seen classes only. For older OV-AVEBench caches with repeated test audio, the loader checks and uses the matching `feats_test_audiowindow.pt` sidecar. The extractor above writes windowed audio directly.

## Reproduction protocol

1. Train three independent models with seeds 123, 1 and 2 for 30 epochs. Use AdamW, a cosine schedule starting at 0.0001, weight decay 0.01, gradient clipping at 1 and batches of 64 with the remainder dropped. JSO is `anchor + 0.5 * signed_separation + 0.5 * occupancy`. It uses one hard negative per background clip and no classification cross-entropy. Occupancy averages squared Hellinger losses over 1, 3 and 7 seconds and the full clip. Gradients flow through the background reference.
2. At epochs 0 through 30, compute the Point threshold and normalization statistics on the full validation split, including unseen labels. Maximize the harmonic mean of seen and unseen Avg on a grid with step 0.125 up to 0.5. Start at −4 for AVE-OV and −1 otherwise. Keep the epoch with highest validation Total Avg. Ties favor lower thresholds and earlier epochs.
3. Freeze the checkpoints. Calibrate the vote threshold τᵥ first. The local guard uses this threshold to identify internal gaps and short positive runs. It weighs the change in score and audio-visual content against both neighboring seconds. Calibrate the final CWC threshold τ on the guarded scores. Each search maximizes mean development Avg across seeds on the same grid from −4 to 0.5 in steps of 0.125. Development rows have a four-byte BLAKE2b digest of the UTF-8 video ID whose big-endian value modulo 10 is below 7.
4. Evaluate each seed with both thresholds fixed. Avg is the mean of accuracy, segment F1 and event F1. F1 includes background and averages over labels present in the prediction or annotation. Event matches require temporal IoU of at least 0.5. Total Avg gives equal weight to each annotation row.

| Dataset | Occupancy temperature | Epochs (123, 1, 2) | Dev rows | τᵥ | τ | Test Total Avg (%) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| OV-AVEBench | 0.01 | 4, 4, 4 | 4,109 | −0.250 | −0.250 | 65.907 ± 0.165 |
| OV-UnAV | 0.01 | 19, 29, 18 | 970 | −1.250 | −1.000 | 63.585 ± 0.143 |
| AVE-OV | 0.04 | 27, 23, 21 | 244 | −1.875 | −1.375 | 77.776 ± 0.445 |

The table reports the mean and sample standard deviation over three independent seeds using the original windowed audio and prompt ensembles. Media, feature tensors and trained checkpoints are excluded from this repository.
