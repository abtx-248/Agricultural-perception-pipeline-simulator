import json
from pathlib import Path

import numpy as np
import pytest

from perception.mapping import Calibration, Pose
from perception.virtual_coverage import simulate


CONFIG = Path(__file__).resolve().parents[1] / "configs" / "synthetic-coverage.json"


def test_calibration_and_pose():
    calibration = Calibration(201, 201, np.array([[0, -.01, 4], [.01, 0, -1], [0, 0, 1]]))
    assert calibration.project(100, 100, Pose(2)) == pytest.approx((5, 0))
    assert calibration.project(0, 0, Pose(0)) == pytest.approx((4, -1))
    assert calibration.project(200, 200, Pose(0)) == pytest.approx((2, 1))
    assert calibration.project(100, 100, Pose(2, 1, np.pi / 2)) == pytest.approx((2, 4))
    with pytest.raises(ValueError, match="outside"):
        calibration.project(201, 100, Pose(0))
    with pytest.raises(ValueError, match="Invalid"):
        Calibration(201, 201, np.zeros((3, 3)))
    with pytest.raises(ValueError, match="horizon"):
        Calibration(201, 201, np.array([[1, 0, 0], [0, 1, 0], [1, 0, -100]]))


def test_known_crossings_coverage_and_rejections():
    config = json.loads(CONFIG.read_text())
    report = simulate(config)
    assert report == simulate(config)
    metrics = report["metrics"]
    assert metrics["covered_weeds"] == ["W1", "W4"]
    assert metrics["missed_weeds"] == 3
    assert metrics["exposed_crops"] == []
    assert metrics["decisions"] == {"scheduled": 2, "duplicate": 4, "outside_nozzle_coverage": 3,
                                    "late": 1, "crop_overlap": 3}
    scheduled = [e for e in report["events"] if e["decision"] == "scheduled"]
    assert [e["nozzle_id"] for e in scheduled] == [1, 2]
    assert [e["crossing_seconds"] for e in scheduled] == pytest.approx([3, 5.2], abs=.001)
    assert [e["command_seconds"] for e in scheduled] == pytest.approx([2.85, 5.05], abs=.001)
    assert len({e["target_id"] for e in scheduled}) == 2


def test_crop_exposure_metric_uses_known_geometry():
    config = json.loads(CONFIG.read_text())
    config["estimated_crop_radius_m"] = 0
    report = simulate(config)
    assert "W3" in report["metrics"]["covered_weeds"]
    assert report["metrics"]["exposed_crops"] == ["C1"]


def test_invalid_frame_timing():
    config = json.loads(CONFIG.read_text())
    config["frames"][0]["ready_seconds"] = -1
    with pytest.raises(ValueError, match="increasing"):
        simulate(config)
