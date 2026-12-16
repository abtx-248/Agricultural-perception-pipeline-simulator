# Milestone 2 validation and single-camera replay

`perception-replay` runs the same CPU ERFNet model used by `perception-evaluate` over an ordered list of PhenoBench validation images. The [six-image manifest](../configs/phenobench-val-six.json) pins the exact RGB and semantic PNGs by SHA-256. It includes two images from each of three acquisition dates and preserves the order listed in the manifest. The camera timestamps used for replay are generated from the configured FPS.

## Run it

Use the [Milestone 1 setup](milestone-1.md) for the local dataset, model source, and checkpoint. If you already installed this project before Milestone 2, reinstall it to register the new command.

```sh
python -m pip install -e '.[erfnet,test]'
python -m pytest -q
```

From the repository root, run the offline validation. Set `DATASET` to the directory containing `val/images` and `val/semantics`. If you are using the assets fetched in this Codex workspace, that directory is `../assets`, the checkpoint is `../assets/semantic-seg-erfnet.ckpt`, and the baseline source is in `../phenobench-baselines`. For an independent checkout, the default paths below follow the Milestone 1 guide.

From replay.py:
- "mode": "offline" if capacity is None else "bounded-simulation"
- "queue_capacity": capacity

```sh
DATASET=data/phenobench
CHECKPOINT=models/semantic-seg-erfnet.ckpt
SOURCE=models/phenobench-baselines/semantic_segmentation/modules/erfnet/erfnet_modified.py

replay() {
  perception-replay --manifest configs/phenobench-val-six.json \
    --dataset "$DATASET" --checkpoint "$CHECKPOINT" --erfnet-source "$SOURCE" "$@"
}

replay --fps 2 --output runs/validation-six
replay --fps 2 --output runs/validation-repeat
replay --fps 2 --queue-capacity 1 --slowdown-ms 750 --output runs/queue-demo
```

- **Offline** processes every frame in manifest order. At 2 FPS the simulated capture times are 0, 0.5, 1.0 seconds, and so on. The command computes the replay timeline without sleeping between frames.
- **Bounded simulation** models one worker. The queue capacity counts waiting frames, excluding the one in service. When a frame arrives to a full queue, the oldest waiting frame is dropped. Each service interval combines measured processing time and the requested extra delay. Neither mode waits for the simulated delay in wall-clock time. Near a queue boundary, small timing changes can affect which frames get dropped.
- **Outputs** are one class-ID PNG per processed frame and `replay.json`. The report includes hashes, frame IDs, capture and service times, queue drops, p50/p95 stage times, throughput, and aggregate metrics computed from summed pixel counts. Bounded-mode metrics describe the frames that survived the queue. The recorded run uses zero discarded warm-up frames. A new output directory is required for each run.

## Recorded checks

- Two offline runs produced identical frame ordering, capture timestamps, prediction PNG hashes, and aggregate scores. Both processed all six frames. The aggregate **mean IoU was 89.81%** and **weed IoU was 73.77%**.
- Against the publisher's ERFNet validation prediction archive, **6,291,423 of 6,291,456 pixels matched**. An additional run using contiguous CHW inputs and direct per-channel reductions, as in the upstream normalizer, produced the same local masks. The cause of the 33 differences is unconfirmed, [Issue #4](https://github.com/abtx-248/Agricultural-perception-pipeline-simulator/issues/4). These are subset results. [Published ERFNet predictions](https://github.com/PRBonn/phenobench-baselines#predictions)
- The 2 FPS queue demo with one waiting slot and 750 ms of extra simulated service time processed three frames and dropped three. Example offline CPU measurements were about 391 ms median inference and 505 ms median total service per processed frame. The report also shows the actual wall-clock processing rate and simulated replay rate.

The fixture files were retrieved from the official archive with byte ranges, checked by the member CRCs, and pinned in the manifest. The full archive MD5 was not checked. Keep input data, masks, and generated run files local. [PhenoBench dataset and terms](https://www.phenobench.org/dataset.html)
