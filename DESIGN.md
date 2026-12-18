# Agricultural Perception Pipeline Simulator

## Objective and starting point

Build a reproducible learning project for agricultural camera perception, model deployment, replay and bench testing. Start with a single labeled sugar beet image and grow toward a multi-camera simulator that reports hypothetical spray coverage and crop exposure. The design draws on public precision-agriculture research. Nozzle events are simulation data and the simulator has no physical actuator interface.

The initial repository contains a README and an MIT license. Begin with a small Python package and a CLI. Add modules only as their milestones need them. Use OpenCV for decoding, overlays and later camera sources, NumPy for masks and geometry, PyTorch CPU for reference inference, and pytest for repeatable tests.

## Data, model and permissions

| Resource | Use and acquisition | Terms and verification |
| --- | --- | --- |
| [PhenoBench v1.1.0](https://www.phenobench.org/dataset.html) | Primary dataset. Download the official 7.6 GB ZIP, check publisher MD5 `5168bba762053725890478432cdbdb1d`, extract locally and pair one validation RGB PNG with its `semantics/` PNG by filename. The labeled patches are 1024 × 1024 and semantic PNGs use 16-bit storage. | Publisher lists CC BY-SA 4.0. Credit Weyler et al., IEEE TPAMI 2024, and follow attribution and share-alike terms when sharing covered adaptations. |
| [PhenoBench semantic baselines](https://github.com/PRBonn/phenobench-baselines#checkpoints) | Use the listed semantic ERFNet checkpoint `semantic-seg-erfnet.ckpt`. DeepLabV3+ is a later semantic comparison. | Checkpoint loading and prediction parity were verified on one fixture in [Milestone 1](docs/milestone-1.md). Separate checkpoint and prediction redistribution terms were not confirmed from the listing. Keep them local and confirm terms before reuse beyond what the publisher permits. |
| [CropAndWeed](https://github.com/cropandweed/cropandweed-dataset) | Follow upstream downloads for a cross-domain set with semantic masks and stem annotations. Map labels with a documented policy and report results separately. | Upstream limits dataset use to non-commercial purposes. Review its licence for the intended use and publication. Cite Steininger et al., WACV 2023. |
| [CWFID](https://github.com/cwfid/dataset) | Use the README download for a small debugging dataset. Combine vegetation masks with plant-type annotations only after verifying encoding and alignment. | Upstream limits data to non-commercial research. Cite Haug and Ostermann. Synthetic fixtures are the default for shared tests. |
| [Sugar Beets 2016](https://www.ipb.uni-bonn.de/data/sugarbeets2016/) | Select one run from the Bonn catalog for timestamped robotics replay. Inspect the archive, calibration and pose fields with pybonirob. The full collection is about 5 TB. | Publisher lists CC BY-SA 4.0. Cite Chebrolu et al., IJRR 2017, and review terms for shared extracts and adaptations. |

Record asset source URL, upstream revision or release, filename, local hash, split, citation and scope of permitted use. Use an explicit local data and weights directory. Keep data, weights, derived engine files, predictions incorporating source imagery, and run output out of Git. Check the terms of dataset, weights, prediction archives and source code independently. In particular, the [original ERFNet PyTorch repository](https://github.com/Eromera/erfnet_pytorch#license) states CC BY-NC 4.0. Check the provenance and license of the exact PhenoBench variant and any transitive source before vendoring. Prefer an independently maintained simulator adapter around a locally provisioned model. The project's MIT license applies to its own material.

## Pipeline contracts

```mermaid
flowchart LR
    A[Frame source] --> B[Preprocess]
    B --> C[Inference backend]
    C --> D[Semantic mask]
    D --> E[Evaluation and overlays]
    D --> F[Ground-plane mapper]
    F --> G[Virtual nozzle scheduler]
    G --> H[Event log and replay visualization]
    I[Ground-truth mask] --> E
```

### Acquisition and preprocessing

- A frame source yields a frame ID, source ID, sequence number, capture or replay timestamp, RGB uint8 image in HWC order, and optional calibration ID. Read outcomes distinguish a frame, end of stream, and source errors. Ground truth joins by source/frame ID outside the camera interface.
- Start with a file, then add an ordered image sequence with explicit FPS and a simulated clock. Introduce recorded video, timestamped robotics replay and optional OpenCV USB capture through the same interface. Treat PhenoBench still-image playback as a synthetic timing workload. When OpenCV loads a color image as BGR, convert it to RGB at the frame-source boundary. Raw Bayer processing belongs to a later source adapter if needed.
- Keep tensor preparation and result decoding shared between backends. Store resize, crop or padding metadata so predictions can be mapped back to source pixels. Keep 1024 × 1024 as the first reference input. Verify channel order, scaling, per-image normalization, shape and logit ordering against the [upstream ERFNet configuration and implementation](https://github.com/PRBonn/phenobench-baselines/tree/main/semantic_segmentation). The config uses a single-image normalizer and three model classes. Read label PNGs unchanged. Use nearest-neighbor resampling for discrete labels.

### Inference and labels

- An inference backend accepts the configured tensor and returns logits of a declared shape and class order. Use a single CPU PyTorch path first. Load trusted checkpoint data on CPU, favor weights-only loading where supported, and validate all expected state-dict keys and shapes. The upstream recipe uses older Python, PyTorch and Lightning with a GPU-configured trainer. Isolate that environment if needed to inspect the checkpoint or generate a reference.
- Internal IDs are 0 background (black), 1 crop (green), and 2 weed (red). For PhenoBench ground truth, map raw ID 3 (partial crop) to 1 and ID 4 (partial weed) to 2. This matches the [official semantic evaluator](https://github.com/PRBonn/phenobench/blob/0edc128ef7f67c8c6577554c7d1a2e382e2ea81f/src/phenobench/evaluation/evaluate_semantics.py#L79-L100), which applies the [same remapping](https://github.com/PRBonn/phenobench/blob/0edc128ef7f67c8c6577554c7d1a2e382e2ea81f/src/phenobench/evaluation/auxiliary/convert.py#L8-L19) to ground truth and predictions before scoring all three classes. Simulator predictions already use IDs 0–2. Reserve 255 as a ground-truth-only ignore marker for inputs that explicitly define ignored pixels. Reject unexpected raw IDs.
- Save the numeric prediction separately from the visual palette. Keep ground truth and predictions on the original pixel grid, and exclude ignored pixels from metric denominators. Optional confidence is derived from logits and should carry the model/config identity.

### Ground mapping and virtual nozzles

- Begin with known synthetic correspondences and a planar homography, then use camera intrinsics, distortion, extrinsics, pose and a common metric ground frame for calibrated replay. Record transform direction, axes, units and timestamp convention. Reject points beyond the calibrated footprint or frames missing required geometry. Evaluate reprojection/ground error against fixtures before using measured imagery.
- Extract candidate locations from weed components with configurable area and confidence for simulation. A canopy centroid is a proxy whose error can be compared with annotated stem positions. Maintain a short-lived ground-coordinate track to deduplicate overlapping frames and cameras.
- Use virtual nozzle footprints in a vehicle frame and replay motion to compute candidate crossing times. The simulator event record includes source/frame ID, target ID, ground coordinate, simulated nozzle ID, observation and scheduled timestamps, and decision/rejection reason. Track coverage, misses, duplicate events, late frames and overlap with known crop areas. Validate with a synthetic moving rig and known crossings before using recorded sequences.
- Introduce bounded per-camera queues after the single-camera replay works. Use lossless deterministic offline mode for evaluation and explicit stale-frame drops in realtime simulation. Expose queue depth, drop reason, frame age and end-to-end latency. Synchronize using a common clock or reject pairs outside a configured skew tolerance.

## Roadmap and exit criteria

| Milestone | Deliverable | Exit evidence |
| --- | --- | --- |
| 1. Single labeled image | Headless CLI decodes an image and mask, runs pretrained PyTorch ERFNet, and emits prediction PNG, side-by-side overlay and JSON. | Offline tests pass and one pinned official validation pair produces interpretable artifacts. See [AGENTS.md](AGENTS.md). |
| 2. Validation and single-camera replay | Pinned validation manifest and fixed-order, configurable-FPS still image replay. Keep capture timestamps distinct from processing time. | Same input order and masks in repeated offline runs, stable aggregate metrics, and measured per-stage latency and queue behavior under a synthetic slowdown. |
| 3. Portable backend | Export fixed-shape batch-one ONNX first, then add an ONNX Runtime CPU adapter. Record exporter, opset, input shape and model digest. | Compare fixed frames with PyTorch using declared numeric/logit tolerances, pixel agreement, and per-class/weed metric deltas. Document any mismatches. |
| 4. Mapping and virtual coverage | Add synthetic pose, camera calibration, projection, virtual nozzle scheduling and event visualization. | Known projection and crossing fixtures pass, including out-of-bounds, crop overlap, duplicates and late observations. |
| 5. Multi-camera recorded replay | Add one selected robotics run and concurrent streams with bounded queues, timestamp matching and deterministic regression replay. | Demonstrate recorded playback, explicit drops and repeatable offline event logs. Report per-camera and aggregate throughput. |
| Optional. Legacy NVIDIA backend | Compare an isolated Windows Quadro M1200 experiment with the CPU reference. | Verified environment, engine build, parity and measured timing, or a documented reason to keep CPU execution. |

### Metrics and tooling

- Sum confusion counts with true IDs as rows and predictions as columns, then compute per-class IoU plus macro IoU over defined classes. Include weed precision and recall, valid/ignored pixel counts, and class support. Represent zero-denominator metrics as null and state how the macro is calculated. Preserve resolution and summarize separate validation subsets explicitly.
- Separate acquisition, preprocessing, inference, postprocessing and end-to-end timings. Report warm-up policy, sample count, p50/p95 latency, throughput and dropped frames. Synchronize GPU work when measuring device latency and record device, dependencies, input size, batch size and precision. Compare default and optimized paths using the same manifest and preprocessing.
- Use versioned configuration for label policy, replay timing and calibration. Store a run manifest with asset digests, settings, software versions and source IDs. Use saved OpenCV overlays and CSV/JSON logs first. Add a dashboard only if inspecting multi-camera runs calls for it.
- Use offline pytest fixtures for pixel/channel correctness, metrics, wrong input, timestamp order, backend contracts, projection and scheduling as stages land. Provide opt-in local integration tests requiring downloaded assets. Proposed layout is `src/perception/`, `tests/`, `configs/`, and `docs/`, with benchmark commands grouped alongside the CLI until they warrant their own directory.

### Windows Quadro M1200 option

NVIDIA lists the Quadro M1200 at compute capability 5.0. NVIDIA identifies TensorRT 8.5.3 as its last Maxwell-supporting release. Begin on macOS CPU and keep Windows CPU and ONNX Runtime CPU available. On the Windows machine, inventory OS, driver, GPU memory and Python version and match them to an available TensorRT 8.5.3 Windows package and its corresponding CUDA, driver and library requirements. Confirm actual SM 5.0 kernel support if trying a PyTorch CUDA build. A toolkit version or an installed driver alone cannot establish wheel compatibility. [NVIDIA legacy GPU list](https://developer.nvidia.com/cuda/gpus/legacy) · [TensorRT 8.5.3 release notes](https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-853/pdf/TensorRT-Release-Notes.pdf)

Use an isolated environment. Test a simple FP32 engine with that installation's `trtexec`, then verify the ERFNet ONNX parser accepts the chosen opset and exact operation set. Build engines locally for the target GPU and runtime, and compare accuracy, memory and latency before drawing performance conclusions. Stop the experiment at CPU parity if the legacy dependencies cannot be matched. No GPU performance has been measured.

## Milestone verification and remaining decisions

- See the [Milestone 1 run](docs/milestone-1.md) for the pinned fixture, source and checkpoint hashes, the working CPU environment and the comparison with publisher predictions.
- [Milestone 2](docs/milestone-2.md) replayed six pinned images in the same order with identical masks and metrics on repeated offline runs. The bounded queue demo processed three frames and dropped three at 2 FPS with one waiting slot and 750 ms of simulated extra service time.
- The six-image PyTorch baseline differed from Bonn's published masks at 33 of 6,291,456 pixels. Bonn's label was the local runner-up at each affected pixel. The same coordinates reproduced through the single-image command and on Windows/NVIDIA. The investigation is paused. [Issue #4](https://github.com/abtx-248/Agricultural-perception-pipeline-simulator/issues/4)
- [Milestone 3](docs/milestone-3.md) exported one FP32 NCHW image per invocation at opset 17 and enabled ONNX Runtime CPU in both CLIs. The runtime uses NumPy preprocessing and reads the class order and export provenance from the graph. ONNX and local PyTorch matched on all six pinned masks, with identical per-class IoUs and a maximum end-to-end logit difference of about 0.0000284.
- [Milestone 4](docs/milestone-4.md) projects synthetic component centroids to world coordinates with a calibrated homography and planar camera pose. A straight rig at 1 m/s schedules virtual circular footprints using known nozzle offsets and a command deadline. Seven frames produced two scheduled events, four duplicate observations, three outside-coverage observations, three crop-overlap observations and one late observation. The scheduled footprints covered two of five known weed centers with zero known crop exposures. Known projection and crossing tests passed.
- Verify redistribution terms before sharing weights, reference predictions or upstream code. Compare local IoU with the official evaluator on the same validation split before reporting benchmark parity.
- For Milestone 5, choose a recorded run and inspect its calibration, poses and timestamps. Replace the synthetic fixed-speed crossing model with recorded motion and connect segmentation outputs to calibrated frame geometry. Set initial latency and queue targets using the replay measurements.
