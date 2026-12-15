import json

import cv2
import numpy as np
import pytest

from perception.phenobench import sha256
from perception.replay import run_replay, schedule


def test_bounded_queue_evicts_oldest_waiting_frame():
    def process(sequence):
        return {"elapsed_seconds": {"service": 0.01}}

    events = sorted(
        schedule(6, 10, process, capacity=1, slowdown=0.24),
        key=lambda event: event["sequence"],
    )
    assert [event["status"] for event in events] == [
        "processed", "dropped", "processed", "dropped", "dropped", "processed",
    ]
    assert [event["capture_seconds"] for event in events] == pytest.approx([0, .1, .2, .3, .4, .5])
    assert events[1]["decision_seconds"] == pytest.approx(0.2)
    assert events[2]["queue_wait_seconds"] == pytest.approx(0.05)
    assert events[5]["peak_waiting_depth"] == 0


@pytest.fixture
def dataset(tmp_path):
    images = tmp_path / "val" / "images"
    masks = tmp_path / "val" / "semantics"
    images.mkdir(parents=True)
    masks.mkdir()
    manifest = tmp_path / "subset.json"
    entries = []
    for sample_id, values in (("z-first", [3, 4]), ("a-second", [0, 255])):
        image = images / f"{sample_id}.png"
        mask = masks / f"{sample_id}.png"
        assert cv2.imwrite(str(image), np.zeros((1, 2, 3), dtype=np.uint8))
        assert cv2.imwrite(str(mask), np.array([values], dtype=np.uint16))
        entries.append({"id": sample_id, "image_sha256": sha256(image), "mask_sha256": sha256(mask)})
    manifest.write_text(json.dumps({
        "version": 1, "dataset": "PhenoBench-v1.1.0", "split": "val", "samples": entries,
    }))
    return manifest


def predict(rgb):
    return np.array([[1, 2]], dtype=np.uint8), {
        "preprocessing": 0.0, "inference": 0.0, "postprocessing": 0.0,
    }


def test_offline_order_repeatability_and_aggregate_counts(tmp_path, dataset):
    first = run_replay(dataset, tmp_path, tmp_path / "first", predict, {}, fps=25)
    second = run_replay(dataset, tmp_path, tmp_path / "second", predict, {}, fps=25)
    assert [frame["sample_id"] for frame in first["frames"]] == ["z-first", "a-second"]
    assert [frame["capture_seconds"] for frame in first["frames"]] == pytest.approx([0, .04])
    assert [frame["prediction_sha256"] for frame in first["frames"]] == [
        frame["prediction_sha256"] for frame in second["frames"]
    ]
    assert first["metrics"] == second["metrics"]
    assert first["metrics"]["confusion_matrix"] == [[0, 1, 0], [0, 1, 0], [0, 0, 1]]
    assert first["metrics"]["valid_pixels"] == 3
    assert first["metrics"]["ignored_pixels"] == 1
    assert first["metrics"]["mean_iou"] == 0.5
    assert first["timings"]["dropped_frames"] == 0
    assert first["timings"]["stage_seconds"]["inference"] == {"p50": 0, "p95": 0}
    assert json.loads((tmp_path / "first" / "replay.json").read_text()) == first


def test_reject_changed_inputs_before_publishing_output(tmp_path, dataset):
    (tmp_path / "val" / "images" / "z-first.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        run_replay(dataset, tmp_path, tmp_path / "out", predict, {}, fps=25)
    assert not (tmp_path / "out").exists()


def test_failed_processing_leaves_no_partial_run(tmp_path, dataset):
    def failing_predict(rgb):
        raise ValueError("Inference failed")

    with pytest.raises(ValueError, match="Inference failed"):
        run_replay(dataset, tmp_path, tmp_path / "out", failing_predict, {}, fps=25)
    assert not (tmp_path / "out").exists()
