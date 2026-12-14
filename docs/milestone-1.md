# Milestone 1 validation

## Install on macOS

From the simulator repository root, create an isolated Python environment and run the synthetic tests.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[erfnet,test]'
python -m pytest -q
```

The tests use generated images and masks. The package also supports installing just `.[test]` to run the image, metrics and output tests without PyTorch. The PyTorch preprocessing test is skipped in that environment.

## Opt-in PhenoBench smoke test

1. Download PhenoBench v1.1.0 from the official dataset page, check the publisher's ZIP MD5 `5168bba762053725890478432cdbdb1d`, and extract it so `data/phenobench/val/images` and `data/phenobench/val/semantics` contain matching files. The full ZIP is 7.6 GB. [Dataset download and terms](https://www.phenobench.org/dataset.html)
2. Use the pinned model source and place the official pretrained checkpoint in `models/`. The CLI checks both file hashes and loads the checkpoint in PyTorch's weights-only mode.

```sh
mkdir -p models
git clone https://github.com/PRBonn/phenobench-baselines.git models/phenobench-baselines
git -C models/phenobench-baselines checkout --detach 78db625441e54c5b64efabeb0d886d020961665b
curl -fL https://www.ipb.uni-bonn.de/html/projects/phenobench/semantic_segmentation/semantic-seg-erfnet.ckpt \
  -o models/semantic-seg-erfnet.ckpt
```

Run the command with the same filename for the source image and its ground-truth mask.

```sh
sample=05-15_00052_P0030859
perception-evaluate \
  --image "data/phenobench/val/images/$sample.png" \
  --mask "data/phenobench/val/semantics/$sample.png" \
  --checkpoint models/semantic-seg-erfnet.ckpt \
  --erfnet-source models/phenobench-baselines/semantic_segmentation/modules/erfnet/erfnet_modified.py \
  --output "runs/$sample"
```

- `prediction.png` stores class IDs 0, 1 and 2 in the original 1024 × 1024 pixel grid.
- `comparison.png` shows the source, ground truth and prediction. Green is crop, red is weed and gray marks ignored ground-truth pixels when present.
- `metrics.json` records the model and input configuration, class order, confusion matrix, per-class IoU, precision and recall, pixel counts, and timings. IoUs are ratios from 0 to 1. The mean uses classes with a defined IoU.

## Recorded run

The smoke test ran on Apple Silicon macOS 27.2.1 with Python 3.14.11, OpenCV 5.1.0 (headless package 5.1.0.95), NumPy 2.5.5 and PyTorch 2.15.0. The official validation pair was extracted with ZIP byte ranges and checked by the ZIP member CRCs. The full archive MD5 was not checked in this run.

| Input | SHA-256 |
| --- | --- |
| Validation RGB PNG | `c27946e22419b6da8f90c972343f70a42cadcfc9cc54805d74c33d396754351d` |
| Validation semantic PNG | `b6bd2b8b34aab29c285d386bd525aeca985f2104be170bfe8bbc0d8a1272a618` |
| Upstream model source | `6b66058a66b022d01dddef9ea5f84a6946c421ec18699b9746ab9a25306fb5ea` |
| ERFNet checkpoint | `06252edf0e4d75a288d5f2d45bd386393e117454787dad93c5cdaa65e2c66fe2` |

The output matched the official ERFNet validation prediction at all 1,048,576 pixels. The check compared decoded class IDs at the original image resolution. To repeat it, download the validation prediction ZIP from the baselines table, extract `val/semantics/05-15_00052_P0030859.png`, and compare it with `prediction.png` as integer arrays. [Official validation predictions](https://github.com/PRBonn/phenobench-baselines#predictions)

Against the human annotations, the single-image IoUs were **99.84% background**, **93.79% crop**, and **49.70% weed**, with **81.11% mean IoU**. Ground-truth partial labels map to their corresponding plant classes as in the official semantic evaluator. These results describe one validation fixture. A benchmark score requires running the validation split and matching the official aggregation.

The dataset is CC BY-SA 4.0. Cite Weyler et al., *PhenoBench*, IEEE TPAMI 2024. Keep the downloaded source, dataset, checkpoint, publisher predictions and run images local. The checkpoint and prediction listings do not state separate redistribution terms. See [the roadmap](../DESIGN.md#data-model-and-permissions) for source and license details.
