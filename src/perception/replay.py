"""Replay a pinned image sequence with an optional simulated camera queue."""

from collections import deque
from dataclasses import dataclass
import json
import math
from pathlib import Path
import platform
import re
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Callable, Iterator

import cv2
import numpy as np

from perception.metrics import summarize, score
from perception.phenobench import CLASS_NAMES, read_pair, sha256


@dataclass(frozen=True)
class Sample:
    sample_id: str
    image: Path
    mask: Path


def load_manifest(path: Path, dataset: Path) -> tuple[dict, list[Sample]]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("version") != 1:
        raise ValueError("Expected a version 1 replay manifest")
    if manifest.get("dataset") != "PhenoBench-v1.1.0" or manifest.get("split") != "val":
        raise ValueError("Expected a PhenoBench v1.1.0 validation manifest")
    entries = manifest.get("samples")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Manifest must list at least one sample")
    ids = set()
    samples = []
    for entry in entries:
        sample_id = entry.get("id") if isinstance(entry, dict) else None
        if not isinstance(sample_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", sample_id):
            raise ValueError(f"Invalid sample ID: {sample_id!r}")
        if sample_id in ids:
            raise ValueError(f"Duplicate manifest sample ID: {sample_id}")
        ids.add(sample_id)
        image = dataset / "val" / "images" / f"{sample_id}.png"
        mask = dataset / "val" / "semantics" / f"{sample_id}.png"
        for asset, field in ((image, "image_sha256"), (mask, "mask_sha256")):
            digest = entry.get(field)
            if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
                raise ValueError(f"Invalid {field} for {sample_id}")
            if not asset.is_file():
                raise FileNotFoundError(f"Missing manifest asset: {asset}")
            if sha256(asset) != digest:
                raise ValueError(f"SHA-256 mismatch for {asset}")
        samples.append(Sample(sample_id, image, mask))
    return manifest, samples


def schedule(
    count: int,
    fps: float,
    process: Callable[[int], dict],
    capacity: int | None = None,
    slowdown: float = 0.0,
) -> Iterator[dict]:
    """Yield one event per scheduled frame, in completion or eviction order."""
    queue = deque()
    next_frame = 0
    clock = 0.0
    while next_frame < count or queue:
        if not queue:
            clock = max(clock, next_frame / fps)
            queue.append(next_frame)
            next_frame += 1
        sequence = queue.popleft()
        captured = sequence / fps
        started = clock
        if capacity is None:
            started = max(started, captured)
        result = process(sequence)
        clock = started + result["elapsed_seconds"]["service"] + slowdown
        peak_depth = len(queue)
        if capacity is not None:
            while next_frame < count and next_frame / fps <= clock:
                if len(queue) == capacity:
                    dropped = queue.popleft()
                    yield {
                        "sequence": dropped,
                        "capture_seconds": dropped / fps,
                        "status": "dropped",
                        "reason": "queue_full_drop_oldest",
                        "decision_seconds": next_frame / fps,
                    }
                queue.append(next_frame)
                peak_depth = max(peak_depth, len(queue))
                next_frame += 1
        yield {
            "sequence": sequence,
            "capture_seconds": captured,
            "status": "processed",
            "start_seconds": started,
            "finish_seconds": clock,
            "queue_wait_seconds": started - captured,
            "frame_age_seconds": clock - captured,
            "peak_waiting_depth": peak_depth,
            **result,
        }


def timing_summary(values: list[float]) -> dict:
    p50, p95 = np.percentile(values, [50, 95])
    return {"p50": float(p50), "p95": float(p95)}


def run_replay(
    manifest_path: Path,
    dataset: Path,
    output: Path,
    predict: Callable[[np.ndarray], tuple[np.ndarray, dict[str, float]]],
    backend: dict,
    fps: float,
    capacity: int | None = None,
    slowdown: float = 0.0,
) -> dict:
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("FPS must be positive and finite")
    if capacity is not None and capacity < 1:
        raise ValueError("Queue capacity must be at least one")
    if not math.isfinite(slowdown) or slowdown < 0 or (slowdown and capacity is None):
        raise ValueError("Slowdown must be finite and nonnegative and requires a replay queue")
    if output.exists():
        raise FileExistsError(f"Use a new output directory: {output}")
    manifest, samples = load_manifest(manifest_path, dataset)
    output.parent.mkdir(parents=True, exist_ok=True)
    source_id = "phenobench-camera-0"
    confusion = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64)
    ignored = 0

    with TemporaryDirectory(prefix=".replay-", dir=output.parent) as temporary:
        staging = Path(temporary) / "run"
        predictions = staging / "predictions"
        predictions.mkdir(parents=True)

        def process(sequence: int) -> dict:
            nonlocal ignored
            sample = samples[sequence]
            started = perf_counter()
            rgb, truth = read_pair(sample.image, sample.mask)
            acquired = perf_counter()
            prediction, inference_stages = predict(rgb)
            predicted = perf_counter()
            metrics = score(truth, prediction)
            confusion[:] += metrics["confusion_matrix"]
            ignored += metrics["ignored_pixels"]
            scored = perf_counter()
            filename = predictions / f"{sample.sample_id}.png"
            if not cv2.imwrite(str(filename), prediction.astype(np.uint8)):
                raise OSError(f"Could not write {filename}")
            written = perf_counter()
            return {
                "prediction_sha256": sha256(filename),
                "elapsed_seconds": {
                    "acquisition": acquired - started,
                    **inference_stages,
                    "scoring": scored - predicted,
                    "write_png": written - scored,
                    "service": written - started,
                },
            }

        started = perf_counter()
        events = list(schedule(len(samples), fps, process, capacity, slowdown))
        wall_seconds = perf_counter() - started
        events.sort(key=lambda event: event["sequence"])
        for event in events:
            event["sample_id"] = samples[event["sequence"]].sample_id
            event["source_id"] = source_id
        processed = [event for event in events if event["status"] == "processed"]
        timings = {
            stage: timing_summary([event["elapsed_seconds"][stage] for event in processed])
            for stage in processed[0]["elapsed_seconds"]
        }
        replay_seconds = max(event["finish_seconds"] for event in processed)
        report = {
            "manifest": manifest,
            "settings": {
                "source_id": source_id,
                "fps": fps,
                "mode": "offline" if capacity is None else "bounded-simulation",
                "queue_capacity": capacity,
                "simulated_extra_service_seconds": slowdown,
                "warmup_frames": 0,
                "partial_labels": {"3": 1, "4": 2},
                "ignore_label": 255,
            },
            "backend": backend,
            "runtime": {
                "python": platform.python_version(), "platform": platform.platform(),
                "opencv": cv2.__version__, "numpy": np.__version__,
            },
            "metrics_scope": "processed frames only",
            "metrics": summarize(confusion, ignored),
            "timings": {
                "frame_count": len(processed),
                "wall_seconds": wall_seconds,
                "wall_processed_fps": len(processed) / wall_seconds,
                "replay_seconds": replay_seconds,
                "replay_processed_fps": len(processed) / replay_seconds,
                "dropped_frames": len(events) - len(processed),
                "peak_waiting_depth": max(event["peak_waiting_depth"] for event in processed),
                "queue_wait_seconds": timing_summary([event["queue_wait_seconds"] for event in processed]),
                "frame_age_seconds": timing_summary([event["frame_age_seconds"] for event in processed]),
                "stage_seconds": timings,
            },
            "frames": events,
        }
        (staging / "replay.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        staging.rename(output)
    return report
