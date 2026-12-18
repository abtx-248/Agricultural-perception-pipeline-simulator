# Milestone 4 mapping and virtual coverage

This milestone models a straight-moving rig with one nadir-view camera and three virtual nozzles. The synthetic field has known crop and weed positions. The simulator produces class masks from this geometry and passes their connected-component centroids through camera projection, tracking and nozzle scheduling.

## Run

Packages from Milestone 1 are sufficient for the geometry and visualization.

```sh
python -m pip install -e '.[test]'
python -m pytest -q
perception-coverage --config configs/synthetic-coverage.json --output runs/coverage-demo
```

The command writes `events.json` and `coverage.png`. Each event includes its frame and target IDs, pixel and ground coordinates, nozzle, capture and result-ready timestamps, crossing and command timestamps, and decision. The map shows scheduled footprints, nozzle paths, plant positions and rejection reasons.

## Geometry and timing

The [fixture](../configs/synthetic-coverage.json) uses a 201 × 201 image and a known planar camera calibration. Pixel coordinates are zero-based column (u) and row (v). In vehicle coordinates, forward x and lateral y are measured in meters. The calibrated footprint spans x=2 to 4 m ahead of the nozzle line and y=-1 to +1 m.

The homography maps pixel centers to the vehicle ground plane:

```text
x = 4 - 0.01 v
y = -1 + 0.01 u
```

The camera pose transforms these coordinates into a world frame. The fixture travels along world x at 1 m/s with fixed heading. A general planar pose can also rotate the projected point, as verified by a 90-degree test. The scheduling model assumes straight travel at the configured constant speed.

The simulator uses component centroids as plant-center estimates. Components touching the frame boundary and those below the configured area threshold are excluded because their centers may be unreliable. The fixture uses ideal masks and all accepted detections have the same implicit confidence. Calibration errors, plant height, sensor errors and detector uncertainty will need consideration for recorded field observations.

Each nozzle has a circular footprint of radius 0.17 m and the nozzle line is at the vehicle origin. Lateral nozzle offsets are -0.4, 0 and +0.4 m. A target at ground x crosses the nozzle line at x / speed. The command must be ready at least 0.15 s before that crossing. The nearest nozzle must reach the target center. A candidate footprint intersecting a known crop centroid plus the estimated crop radius is rejected. Crop estimates come from observed masks. Repeated observations within 0.08 m reuse a target ID and a previously scheduled target cannot fire twice.

All times are simulated seconds from the start of the run. A virtual footprint is centered at the scheduled crossing. The model does not represent liquid dose, valve dynamics, crop damage or physical hardware control.

## Recorded checks

- The center pixel projects to (3, 0) m in vehicle coordinates. Corner locations, a translated and rotated pose, invalid homographies and out-of-footprint pixels are tested. The known crossing times for W1 and W4 are reproduced within 1 ms at 1 m/s.
- Seven camera frames detect five synthetic weeds and one crop. Two virtual footprints cover W1 and W4. The other three weeds are missed for specific reasons, and the known crop disk is untouched.
- The following counts are per observed component, so repeated rejected observations count separately.

| Decision | Count |
| --- | ---: |
| Scheduled | 2 |
| Duplicate | 4 |
| Outside nozzle coverage | 3 |
| Crop overlap | 3 |
| Late | 1 |

Coverage is measured using ground-truth weed centers and crop-disk intersections with scheduled footprints. A separate test reduces the estimated crop radius and confirms the known crop exposure metric detects the resulting overlap. Repeated runs give identical event records.

Next, recorded replay will require calibrated frame poses and timestamps, observation lifetimes and multi-camera association, and broader coverage verification using recorded imagery. The PhenoBench stills used for Milestones 1–3 lack metric camera poses for this synthetic field.
