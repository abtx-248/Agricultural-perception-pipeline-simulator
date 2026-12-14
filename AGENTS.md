# Working on the Agricultural Perception Pipeline Simulator

Read [the design roadmap](DESIGN.md) before implementing. This repository starts with a README and an MIT license. The roadmap describes proposed modules and commands.

## Next task — Milestone 1

When asked to implement Milestone 1, build a repeatable single-image evaluator for macOS CPU using Python, OpenCV, NumPy, and pretrained PhenoBench ERFNet in PyTorch. Use the following order.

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
