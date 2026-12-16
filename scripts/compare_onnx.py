"""Compare the portable backend and PyTorch on a pinned validation manifest."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from perception.erfnet import ERFNet, preprocess
from perception.metrics import score, summarize
from perception.onnx_cpu import ONNXERFNet
from perception.onnx_cpu import preprocess as preprocess_onnx
from perception.phenobench import CLASS_NAMES, read_pair
from perception.replay import load_manifest

ATOL = 1e-4
RTOL = 1e-4
MIN_AGREEMENT = 0.9999
MAX_IOU_DELTA = 0.001


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "dataset", "checkpoint", "erfnet-source", "onnx-model", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    manifest, samples = load_manifest(args.manifest, args.dataset)
    reference = ERFNet(args.erfnet_source, args.checkpoint)
    portable = ONNXERFNet(args.onnx_model)
    counts = np.zeros((2, 3, 3), dtype=np.int64)
    ignored_pixels = 0
    frames = []
    for sample in samples:
        rgb, truth = read_pair(sample.image, sample.mask)
        with torch.inference_mode():
            tensor = preprocess(rgb)
            expected = reference.network(tensor).numpy()
        shared_input = portable.logits(tensor.numpy())
        actual = portable.logits(preprocess_onnx(rgb))
        expected_mask = expected.argmax(axis=1)[0]
        actual_mask = actual.argmax(axis=1)[0]
        ref_score = score(truth, expected_mask)
        counts[0] += ref_score["confusion_matrix"]
        counts[1] += score(truth, actual_mask)["confusion_matrix"]
        ignored_pixels += ref_score["ignored_pixels"]
        frames.append({
            "sample_id": sample.sample_id,
            "pixels": truth.size,
            "different_pixels": int(np.count_nonzero(expected_mask != actual_mask)),
            "max_abs_logit_delta": float(np.max(np.abs(actual - expected))),
            "outside_logit_tolerance": int(np.count_nonzero(
                ~np.isclose(actual, expected, atol=ATOL, rtol=RTOL))),
            "shared_input_max_abs_logit_delta": float(np.max(np.abs(shared_input - expected))),
            "shared_input_outside_logit_tolerance": int(np.count_nonzero(
                ~np.isclose(shared_input, expected, atol=ATOL, rtol=RTOL))),
        })
    reference_scores, portable_scores = [summarize(count, ignored_pixels) for count in counts]
    deltas = {}
    for name in CLASS_NAMES:
        first, second = [metrics["per_class"][name]["iou"] for metrics in (reference_scores, portable_scores)]
        deltas[name] = second - first if first is not None and second is not None else None
    agreement = 1 - sum(frame["different_pixels"] for frame in frames) / sum(frame["pixels"] for frame in frames)
    missing_iou_matches = all(
        (reference_scores["per_class"][name]["iou"] is None)
        == (portable_scores["per_class"][name]["iou"] is None)
        for name in CLASS_NAMES
    )
    passed = (
        agreement >= MIN_AGREEMENT
        and missing_iou_matches
        and all(abs(delta) <= MAX_IOU_DELTA for delta in deltas.values() if delta is not None)
        and all(not frame["outside_logit_tolerance"] and not frame["shared_input_outside_logit_tolerance"]
                for frame in frames)
    )
    report = {
        "passed": passed,
        "thresholds": {"atol": ATOL, "rtol": RTOL, "min_pixel_agreement": MIN_AGREEMENT,
                       "max_abs_class_iou_delta": MAX_IOU_DELTA},
        "manifest": manifest,
        "pytorch": reference.metadata,
        "onnx_runtime": portable.metadata,
        "pixel_agreement": agreement,
        "class_iou_deltas": deltas,
        "pytorch_metrics": reference_scores,
        "onnx_metrics": portable_scores,
        "frames": frames,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Pixel agreement {agreement:.8%}. Parity passed: {passed}. Report: {args.output}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
