import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from perception.cli import evaluate_image
from perception.metrics import score
from perception.phenobench import read_pair, remap_mask


def make_pair(directory: Path, raw: np.ndarray) -> tuple[Path, Path]:
    image_dir = directory / "images"
    mask_dir = directory / "semantics"
    image_dir.mkdir()
    mask_dir.mkdir()
    image_path = image_dir / "sample.png"
    mask_path = mask_dir / "sample.png"
    image = np.tile(np.array([7, 20, 200], dtype=np.uint8), (2, 3, 1))
    assert cv2.imwrite(str(image_path), image)
    assert cv2.imwrite(str(mask_path), raw)
    return image_path, mask_path


def test_decode_and_evaluate(tmp_path):
    raw = np.array([[0, 1, 2], [3, 4, 255]], dtype=np.uint16)
    image, mask = make_pair(tmp_path, raw)
    expected = np.array([[0, 1, 2], [1, 2, 255]], dtype=np.uint8)
    rgb, truth = read_pair(image, mask)
    np.testing.assert_array_equal(truth, expected)
    assert rgb[0, 0].tolist() == [200, 20, 7]

    prediction = np.array([[0, 2, 2], [1, 0, 2]], dtype=np.uint8)
    output = tmp_path / "run"
    report = evaluate_image(image, mask, output, lambda rgb: prediction, {"name": "fake"})
    saved = json.loads((output / "metrics.json").read_text())
    assert saved["metrics"] == report["metrics"]
    assert saved["sample_id"] == "sample"
    assert saved["metrics"]["confusion_matrix"] == [[1, 0, 0], [0, 1, 1], [1, 0, 1]]
    assert saved["metrics"]["per_class"]["weed"]["iou"] == pytest.approx(1 / 3)
    assert saved["metrics"]["per_class"]["weed"]["precision"] == 0.5
    assert saved["metrics"]["per_class"]["weed"]["recall"] == 0.5
    assert saved["metrics"]["ignored_pixels"] == 1
    assert saved["metrics"]["valid_pixels"] == 5
    assert (output / "comparison.png").is_file()
    np.testing.assert_array_equal(
        cv2.imread(str(output / "prediction.png"), cv2.IMREAD_UNCHANGED), prediction,
    )


def test_reject_unknown_label_without_truncating_16_bit_ids():
    with pytest.raises(ValueError, match="257"):
        remap_mask(np.array([[257]], dtype=np.uint16))


def test_reject_wrong_mask_shape(tmp_path):
    image, mask = make_pair(tmp_path, np.zeros((3, 2), dtype=np.uint16))
    with pytest.raises(ValueError, match="Mask shape"):
        read_pair(image, mask)


def test_reject_mismatched_ids_and_missing_input(tmp_path):
    image, mask = make_pair(tmp_path, np.zeros((2, 3), dtype=np.uint16))
    with pytest.raises(FileNotFoundError, match="Missing input"):
        read_pair(image, mask.with_name("missing.png"))
    other = mask.with_name("other.png")
    mask.rename(other)
    with pytest.raises(ValueError, match="same sample ID"):
        read_pair(image, other)


def test_absent_classes_and_entirely_ignored_image():
    soil = np.array([[0]], dtype=np.uint8)
    metrics = score(soil, soil)
    assert metrics["per_class"]["weed"]["iou"] is None
    assert metrics["mean_iou"] == 1.0
    assert score(np.array([[255]], dtype=np.uint8), soil)["mean_iou"] is None


def test_wrong_prediction_shape_or_labels():
    truth = np.array([[0]], dtype=np.uint8)
    with pytest.raises(ValueError, match="Prediction shape"):
        score(truth, np.zeros((2, 1), dtype=np.uint8))
    with pytest.raises(ValueError, match="class IDs"):
        score(truth, np.array([[255]], dtype=np.uint8))
