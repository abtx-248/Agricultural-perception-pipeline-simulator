"""Command-line entry point for single-camera image replay."""

import argparse
from pathlib import Path
from time import perf_counter

import cv2

from perception.replay import run_replay


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a pinned PhenoBench image sequence with ERFNet.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True, help="Root containing val/images and val/semantics")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--erfnet-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--fps", type=float, default=2.0, help="Simulated camera frame rate")
    parser.add_argument("--queue-capacity", type=int, help="Enable bounded simulation with this many waiting slots")
    parser.add_argument("--slowdown-ms", type=float, default=0, help="Extra simulated service time per frame")
    args = parser.parse_args()

    try:
        from perception.erfnet import ERFNet

        started = perf_counter()
        backend = ERFNet(args.erfnet_source, args.checkpoint)
        backend.metadata["load_seconds"] = perf_counter() - started
        result = run_replay(
            args.manifest, args.dataset, args.output, backend.predict_timed, backend.metadata,
            fps=args.fps, capacity=args.queue_capacity, slowdown=args.slowdown_ms / 1000,
        )
    except ImportError as error:
        parser.exit(1, f"error: install the ERFNet extra with pip install '.[erfnet]': {error}\n")
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"error: {error}\n")
    timings = result["timings"]
    print(f"Processed {timings['frame_count']} frames, dropped {timings['dropped_frames']}.")
    print(f"Wrote {args.output / 'replay.json'} and prediction masks.")
