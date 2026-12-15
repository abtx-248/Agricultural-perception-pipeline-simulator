"""Run a single annotated image through a segmentation backend."""

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter
from typing import Callable

import cv2
import numpy as np

from perception.metrics import score
from perception.phenobench import CLASS_NAMES, IGNORE, read_pair

# OpenCV draws and saves in BGR.
PALETTE = np.zeros((256, 3), dtype=np.uint8)
PALETTE[1] = (0, 255, 0)
PALETTE[2] = (0, 0, 255)
PALETTE[IGNORE] = (180, 180, 180)


def comparison(rgb: np.ndarray, truth: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    panels = [image]
    for mask in (truth, prediction):
        blended = cv2.addWeighted(image, 0.5, PALETTE[mask], 0.5, 0)
        panels.append(np.where((mask != 0)[..., None], blended, image))

    width = max(image.shape[1], 160)
    labeled = []
    for title, panel in zip(("Source image", "Ground truth", "Prediction"), panels):
        framed = cv2.copyMakeBorder(panel, 32, 0, 0, width - panel.shape[1], cv2.BORDER_CONSTANT)
        cv2.putText(framed, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        labeled.append(framed)
    return np.concatenate(labeled, axis=1)


def evaluate_image(
    image_path: Path,
    mask_path: Path,
    output: Path,
    predict: Callable[[np.ndarray], np.ndarray],
    backend_metadata: dict,
) -> dict:
    start = perf_counter()
    rgb, truth = read_pair(image_path, mask_path)
    loaded = perf_counter()
    prediction = predict(rgb)
    inferred = perf_counter()
    metrics = score(truth, prediction)
    overlay = comparison(rgb, truth, prediction.astype(np.uint8))
    evaluated = perf_counter()

    output.mkdir(parents=True, exist_ok=True)
    for filename, image in (("prediction.png", prediction.astype(np.uint8)), ("comparison.png", overlay)):
        if not cv2.imwrite(str(output / filename), image):
            raise OSError(f"Could not write {output / filename}")
    written = perf_counter()

    report = {
        "sample_id": image_path.stem,
        "image_shape_hw": list(truth.shape),
        "class_order": CLASS_NAMES,
        "ground_truth_mapping": {"0": 0, "1": 1, "2": 2, "3": 1, "4": 2, "255": IGNORE},
        "backend": backend_metadata,
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "opencv": cv2.__version__,
            "numpy": np.__version__,
        },
        "metrics": metrics,
        "elapsed_seconds": {
            "load": loaded - start,
            "preprocess_inference_decode": inferred - loaded,
            "score_and_visualize": evaluated - inferred,
            "write_pngs": written - evaluated,
            "evaluation_total": written - start,
        },
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PhenoBench ERFNet on one annotated image.")
    parser.add_argument("--image", type=Path, required=True, help="Path to the RGB image")
    parser.add_argument("--mask", type=Path, required=True, help="Path to the paired semantic PNG")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to the official ERFNet checkpoint")
    parser.add_argument("--erfnet-source", type=Path, required=True, help="Path to trusted upstream erfnet_modified.py")
    parser.add_argument("--output", type=Path, required=True, help="Directory for prediction, comparison and metrics")
    args = parser.parse_args()

    try:
        from perception.erfnet import ERFNet

        started = perf_counter()
        backend = ERFNet(args.erfnet_source, args.checkpoint)
        backend.metadata["load_seconds"] = perf_counter() - started
        evaluate_image(args.image, args.mask, args.output, backend, backend.metadata)
    except ImportError as error:
        parser.exit(1, f"error: install the ERFNet extra with pip install '.[erfnet]': {error}\n")
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"error: {error}\n")
    print(f"Wrote prediction.png, comparison.png and metrics.json to {args.output}")


if __name__ == "__main__":
    main()
