# Agricultural Perception Pipeline Simulator

Demonstration project for evaluating agricultural perception technologies. The simulator will replay field imagery, segment crops and weeds, and turn detections into virtual nozzle events.

- [Design, resources, and implementation roadmap](DESIGN.md)
- [Codex instructions and Milestone 1 acceptance criteria](AGENTS.md)

Milestone 1 evaluates one annotated PhenoBench image with pretrained ERFNet on CPU and saves a predicted mask, comparison overlay and evaluation report. Follow the [installation and validation guide](docs/milestone-1.md) to reproduce the run. See [LICENSE](LICENSE) for the project license.

Milestone 2 validates a pinned PhenoBench subset and replays it as a single camera at a configurable frame rate. The [replay guide](docs/milestone-2.md) shows the lossless validation and bounded queue commands.

Milestone 3 adds a fixed-shape ERFNet export and ONNX Runtime CPU inference to both commands. The [portable backend guide](docs/milestone-3.md) includes the export, runtime setup, and six-image parity check.

Milestone 4 maps synthetic semantic masks to metric ground coordinates, associates repeated detections, and schedules virtual nozzle events. The [mapping and coverage guide](docs/milestone-4.md) includes the synthetic fixture, timing rules, output map, and coverage checks.
