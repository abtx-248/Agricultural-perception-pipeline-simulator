"""Deterministic ground mapping and virtual nozzle scheduling for a synthetic moving rig."""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from perception.mapping import Calibration, Pose, centers


def overlaps(point, center, radius):
    return math.dist(point, center) <= radius


def render_mask(plants, calibration, pose):
    """Render ideal class labels by evaluating world coordinates at each pixel center."""
    rows, columns = np.indices((calibration.height, calibration.width))
    homogeneous = calibration.homography @ np.stack(
        (columns.ravel(), rows.ravel(), np.ones(rows.size)),
    )
    forward, lateral = homogeneous[:2] / homogeneous[2]
    x, y = pose.x + forward, pose.y + lateral
    mask = np.zeros(rows.size, dtype=np.uint8)
    for plant in plants:
        inside = (x - plant["x"])**2 + (y - plant["y"])**2 <= plant["radius"]**2
        mask[inside] = plant["class_id"]
    return mask.reshape(rows.shape)


def simulate(config):
    calibration = Calibration(**config["calibration"])
    speed = config["speed_mps"]
    nozzle_y = config["nozzle_lateral_m"]
    radius = config["footprint_radius_m"]
    lead = config["command_lead_seconds"]
    crop_radius = config["estimated_crop_radius_m"]
    track_radius = config["dedup_radius_m"]
    min_area = config["min_component_pixels"]
    plants = config["plants"]
    frames = config["frames"]
    if (not frames or speed <= 0 or radius <= 0 or lead < 0 or crop_radius < 0
            or track_radius <= 0 or min_area < 1 or not nozzle_y
            or not all(math.isfinite(v) for v in (speed, radius, lead, crop_radius, track_radius, *nozzle_y))):
        raise ValueError("Invalid simulation parameters")
    previous_capture = previous_ready = -1.0
    tracks = []
    crop_positions = []
    events = []
    frame_log = []

    for sequence, frame in enumerate(frames):
        capture, ready = frame["capture_seconds"], frame["ready_seconds"]
        if (not math.isfinite(capture) or not math.isfinite(ready) or capture < 0
                or capture <= previous_capture or ready < capture or ready < previous_ready):
            raise ValueError("Frames must have increasing capture and nondecreasing valid ready times")
        previous_capture, previous_ready = capture, ready
        pose = Pose(speed * capture)
        mask = render_mask(plants, calibration, pose)
        for pixel in centers(mask, 1, min_area):
            point = calibration.project(*pixel, pose)
            if not any(overlaps(point, old, track_radius) for old in crop_positions):
                crop_positions.append(point)

        for pixel in centers(mask, 2, min_area):
            point = calibration.project(*pixel, pose)
            target = next((track for track in tracks if overlaps(point, track["point"], track_radius)), None)
            if target is None:
                target = {"id": len(tracks), "point": point, "scheduled": False}
                tracks.append(target)

            index = min(range(len(nozzle_y)), key=lambda i: abs(point[1] - nozzle_y[i]))
            crossing = point[0] / speed
            footprint = (point[0], nozzle_y[index])
            event = {
                "source_id": "synthetic-camera-0", "frame_id": sequence, "target_id": target["id"],
                "pixel_xy": list(pixel), "ground_xy_m": list(point),
                "capture_seconds": capture, "ready_seconds": ready,
                "nozzle_id": index, "crossing_seconds": crossing,
                "command_seconds": crossing - lead, "footprint_xy_m": list(footprint),
            }
            if target["scheduled"]:
                decision = "duplicate"
            elif abs(point[1] - nozzle_y[index]) > radius:
                decision = "outside_nozzle_coverage"
            elif ready > crossing - lead:
                decision = "late"
            elif any(overlaps(footprint, crop, radius + crop_radius) for crop in crop_positions):
                decision = "crop_overlap"
            else:
                decision = "scheduled"
                target["scheduled"] = True
            event["decision"] = decision
            events.append(event)
        frame_log.append({"frame_id": sequence, "capture_seconds": capture,
                          "ready_seconds": ready, "vehicle_x_m": pose.x})

    fired = [event for event in events if event["decision"] == "scheduled"]
    covered = []
    exposed = []
    for plant in plants:
        # Weed coverage uses center hit; crop exposure uses intersection with its known disk.
        point = (plant["x"], plant["y"])
        extra = plant["radius"] if plant["class_id"] == 1 else 0.0
        if any(overlaps(point, event["footprint_xy_m"], radius + extra) for event in fired):
            (exposed if plant["class_id"] == 1 else covered).append(plant["id"])
    total_weeds = sum(plant["class_id"] == 2 for plant in plants)
    decisions = {reason: sum(event["decision"] == reason for event in events) for reason in (
        "scheduled", "duplicate", "outside_nozzle_coverage", "late", "crop_overlap",
    )}
    return {
        "config": config, "frames": frame_log, "events": events,
        "metrics": {"decisions": decisions, "weed_count": total_weeds,
                    "covered_weeds": covered, "missed_weeds": total_weeds - len(covered),
                    "exposed_crops": exposed},
    }


def draw_coverage(report):
    config = report["config"]
    plants = config["plants"]
    radius = config["footprint_radius_m"]
    width, height = 1100, 500
    canvas = np.full((height, width, 3), 247, dtype=np.uint8)
    x_max = max(plant["x"] for plant in plants) + 0.5
    y_max = max(abs(plant["y"]) for plant in plants) + 0.35
    scale = min((width - 140) / x_max, (height - 170) / (2 * y_max))

    def pixel(x, y):
        return (int(72 + x * scale), int(266 - y * scale))

    cv2.putText(canvas, "Virtual nozzle coverage | synthetic field", (30, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (35, 35, 35), 2, cv2.LINE_AA)
    for lateral in config["nozzle_lateral_m"]:
        cv2.line(canvas, pixel(0, lateral), pixel(x_max, lateral), (190, 190, 190), 1)
    for x in range(math.ceil(x_max)):
        u, v = pixel(x, 0)
        cv2.line(canvas, (u, 86), (u, 414), (225, 225, 225), 1)
        cv2.putText(canvas, f"{x} m", (u - 10, 438), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (85, 85, 85), 1)
    for event in report["events"]:
        if event["decision"] == "scheduled":
            cv2.circle(canvas, pixel(*event["footprint_xy_m"]), round(radius * scale), (220, 145, 35), 2)
    for plant in plants:
        center = pixel(plant["x"], plant["y"])
        color = (45, 150, 45) if plant["class_id"] == 1 else (50, 55, 210)
        cv2.circle(canvas, center, max(3, round(plant["radius"] * scale)), color, -1)
        label = plant["id"]
        if plant["class_id"] == 2:
            matching = [event for event in report["events"]
                        if overlaps((plant["x"], plant["y"]), event["ground_xy_m"],
                                    config["dedup_radius_m"])]
            scheduled = next((event for event in matching if event["decision"] == "scheduled"), None)
            if scheduled is not None:
                label += f" fired {scheduled['crossing_seconds']:.1f}s"
            elif matching:
                label += " " + matching[0]["decision"].replace("_", " ")
        cv2.putText(canvas, label, (center[0] + 8, center[1] - 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (40, 40, 40), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Green: crop   Red: weed   Blue ring: scheduled footprint   Gray: nozzle paths",
                (30, 475), cv2.FONT_HERSHEY_SIMPLEX, 0.51, (50, 50, 50), 1, cv2.LINE_AA)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = simulate(json.loads(args.config.read_text()))
        args.output.mkdir(parents=True, exist_ok=False)
        if not cv2.imwrite(str(args.output / "coverage.png"), draw_coverage(report)):
            raise OSError("Could not write coverage image")
        (args.output / "events.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    except (OSError, ValueError, KeyError, TypeError, cv2.error) as error:
        parser.exit(1, f"error: {error}\n")
    print(f"Wrote {args.output / 'events.json'} and coverage.png")


if __name__ == "__main__":
    main()
