# Working on the Agricultural Perception Pipeline Simulator

Read [the design roadmap](DESIGN.md) before implementing. For the current command and recorded run, see [Milestone 1 validation](docs/milestone-1.md).

## Milestone 1 implementation and acceptance

Milestone 1 is a repeatable single-image evaluator for macOS CPU using Python, OpenCV, NumPy, and pretrained PhenoBench ERFNet in PyTorch. Use this checklist when changing or verifying it.

1. Record the official dataset version, selected validation image ID, ERFNet source revision, checkpoint URL/hash and reuse terms. Confirm the checkpoint resolves, inspect its format, and reproduce its preprocessing and class mapping. If the real model path is blocked, record the specific failure and finish the locally testable parts.
2. Add minimal Python packaging, a documented virtual-environment setup, a headless CLI, and gitignore rules for local datasets, weights and run artifacts. Accept explicit image, semantic-mask, checkpoint, and output paths. Use a small dataset adapter to pair IDs deterministically, and report missing files, unknown labels, and shape mismatches clearly.
3. Load the RGB image and integer mask, remap labels, run the pretrained network in evaluation/inference mode on CPU, and return class IDs in the original image grid. Validate checkpoint keys, tensor shape and class order. Use a tiny injectable test backend to exercise pipeline wiring offline.
4. Write the class-ID PNG, labeled comparison visualization and machine-readable evaluation report. Include the fixture ID, configuration, checkpoint digest, pixel counts, confusion matrix, per-class metrics and elapsed times. Give the user a reproducible command.
5. Run offline pytest tests and attempt the opt-in real-data smoke test. Report both results and record the exact environment and fixture. Keep any third-party visual outputs local pending an artifact-specific redistribution review.

### Acceptance criteria

- A clean CPU environment can install the package and run offline tests without network, GPU, or GUI after dependencies are installed.
- One official validation image and its paired semantic PNG yield a same-size prediction containing only IDs 0, 1 and 2, a ground-truth/prediction comparison, and a parseable metrics report. A synthetic smoke test verifies the workflow but cannot satisfy this real-checkpoint criterion.
- Tests exercise RGB/BGR conversion, preservation of integer labels, PhenoBench partial-label remapping (3 → 1 and 4 → 2), explicit ignore handling, wrong shape, unknown labels, absent classes, and a confusion matrix with known values.
- Report whether the local output was compared with official baseline predictions. Explain differences in image geometry or label policy before interpreting a score.
- Keep this task scoped to the image path. Replay, ONNX, TensorRT, ground mapping, dashboards and nozzle simulation have later milestones. Any spray behavior in this project is virtual.

## Milestone 2 implementation and acceptance

- Follow the [replay guide](docs/milestone-2.md). Keep the pinned manifest ordered and verify both input digests for each frame.
- Confirm repeated offline runs produce the same sample order, prediction hashes, and aggregate confusion matrix. Sum counts before calculating aggregate IoU.
- Verify bounded replay with a fixed service-time test and report real stage latency and drops from an opt-in ERFNet run. Keep simulated capture times and measured processing times distinct.
