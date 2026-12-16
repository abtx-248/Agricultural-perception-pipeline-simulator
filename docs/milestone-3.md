# Milestone 3 portable backend

The export is a single ONNX file with the ERFNet weights embedded. The graph takes one normalized float32 RGB tensor in NCHW order, `[1, 3, 1024, 1024]`, and returns a float32 logit tensor of the same shape. Output channels are background, crop, and weed. The adapter standardizes each image channel in NumPy and selects the highest-scoring class per pixel.

## Export

From the repository root, follow the [Milestone 1 guide](milestone-1.md) to provision the pinned ERFNet source and checkpoint. Install the export extra and run:

```sh
python -m pip install -e '.[export]'
perception-export-onnx \
  --checkpoint models/semantic-seg-erfnet.ckpt \
  --erfnet-source models/phenobench-baselines/semantic_segmentation/modules/erfnet/erfnet_modified.py \
  --output models/erfnet.onnx
```

The exporter checks the graph, embeds the export method, opset, PyTorch version, class order, and source and checkpoint digests in its metadata, and prints the resulting file SHA-256. Keep the exported weights local pending the upstream redistribution check.

## Run on CPU

In an inference environment, the `onnx` extra installs ONNX Runtime. The runtime path works without PyTorch, the original checkpoint, or the upstream Python source.

```sh
python -m pip install -e '.[onnx]'
sample=05-15_00052_P0030859
perception-evaluate --onnx-model models/erfnet.onnx \
  --image "data/phenobench/val/images/$sample.png" \
  --mask "data/phenobench/val/semantics/$sample.png" \
  --output runs/onnx-single

perception-replay --onnx-model models/erfnet.onnx \
  --manifest configs/phenobench-val-six.json --dataset data/phenobench \
  --output runs/onnx-validation
```

Both commands record the model file digest and runtime metadata in their JSON reports. The original PyTorch arguments remain available.

## Reproduce the parity check

Install both optional extras and use the same six image pairs as in the [Milestone 2 guide](milestone-2.md).

```sh
python -m pip install -e '.[export,onnx]'
python scripts/compare_onnx.py \
  --manifest configs/phenobench-val-six.json --dataset data/phenobench \
  --checkpoint models/semantic-seg-erfnet.ckpt \
  --erfnet-source models/phenobench-baselines/semantic_segmentation/modules/erfnet/erfnet_modified.py \
  --onnx-model models/erfnet.onnx --output runs/onnx-parity.json
```

The script checks logits with absolute and relative tolerances of `1e-4`, requires at least 99.99% pixel agreement and limits absolute per-class IoU deltas to 0.001. It checks both shared-input inference and full inference with each backend's preprocessing.

## Recorded result

| Property | Value |
| --- | --- |
| Exporter | PyTorch 2.15.0, `torch.onnx.export`, TorchScript mode |
| ONNX | 1.23.2, opset 17 |
| Input shape | `[1, 3, 1024, 1024]` float32 NCHW |
| Model SHA-256 | `44700bdd2fdbf6594f80be0c35eaf51c615676608dc937f43a01013631038bb1` |
| Runtime | ONNX Runtime 1.32.0, CPUExecutionProvider, Apple Silicon macOS |

ONNX Runtime matched PyTorch at all 6,291,456 pixels. Every class IoU, including weed IoU, was identical. The largest absolute logit difference was 0.00002242 with shared input and 0.00002837 end to end. All logits passed the declared tolerances. This comparison uses the local PyTorch backend as the reference. The 33 differences with the published masks remain tracked separately. [Issue #4](https://github.com/abtx-248/Agricultural-perception-pipeline-simulator/issues/4)
