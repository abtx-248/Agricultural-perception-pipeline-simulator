"""CPU inference using an explicitly provisioned PhenoBench ERFNet source file."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from pickle import UnpicklingError
from time import perf_counter

import numpy as np
import torch

from perception.phenobench import CLASS_NAMES, sha256

IMAGE_SHAPE = (1024, 1024)
SOURCE_REVISION = "78db625441e54c5b64efabeb0d886d020961665b"
SOURCE_SHA256 = "6b66058a66b022d01dddef9ea5f84a6946c421ec18699b9746ab9a25306fb5ea"
CHECKPOINT_SHA256 = "06252edf0e4d75a288d5f2d45bd386393e117454787dad93c5cdaa65e2c66fe2"


def preprocess(rgb: np.ndarray) -> torch.Tensor:
    channels = torch.from_numpy(rgb).permute(2, 0, 1).to(torch.float32) / 255
    means = channels.mean(dim=(1, 2), keepdim=True)
    deviations = channels.std(dim=(1, 2), correction=1, keepdim=True)
    return ((channels - means) / (deviations + 1e-17)).unsqueeze(0)


class ERFNet:
    def __init__(self, source: Path, checkpoint: Path):
        for path in (source, checkpoint):
            if not path.is_file():
                raise FileNotFoundError(f"Missing ERFNet input: {path}")

        source_digest = sha256(source)
        checkpoint_digest = sha256(checkpoint)
        if source_digest != SOURCE_SHA256:
            raise ValueError(f"ERFNet source must match the pinned PhenoBench revision {SOURCE_REVISION}")
        if checkpoint_digest != CHECKPOINT_SHA256:
            raise ValueError("Checkpoint digest does not match the pinned PhenoBench ERFNet weights")

        spec = spec_from_file_location("_phenobench_erfnet", source)
        if spec is None or spec.loader is None:
            raise ValueError(f"Expected the upstream erfnet_modified.py file: {source}")
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        network = module.ERFNetModel(num_classes=len(CLASS_NAMES), pretrained=False)

        try:
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        except (UnpicklingError, RuntimeError, EOFError) as error:
            raise ValueError(f"Could not load ERFNet checkpoint in weights-only mode: {error}") from error
        state_dict = payload.get("state_dict") if isinstance(payload, dict) else None
        if not isinstance(state_dict, dict):
            raise ValueError("Expected a PhenoBench Lightning checkpoint with a state_dict")
        network_state = {
            key.removeprefix("network."): value
            for key, value in state_dict.items()
            if key.startswith("network.")
        }
        try:
            network.load_state_dict(network_state, strict=True)
        except RuntimeError as error:
            raise ValueError(f"Checkpoint does not match the PhenoBench ERFNet network: {error}") from error
        self.network = network.eval()
        self.metadata = {
            "name": "phenobench-erfnet",
            "device": "cpu",
            "torch_version": str(torch.__version__),
            "checkpoint_sha256": checkpoint_digest,
            "source_revision": SOURCE_REVISION,
            "source_sha256": source_digest,
            "input_shape_nchw": [1, 3, *IMAGE_SHAPE],
            "preprocessing": "RGB / 255, per-image channel mean and sample standard deviation",
            "class_order": CLASS_NAMES,
        }

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        prediction, _ = self.predict_timed(rgb)
        return prediction

    def predict_timed(self, rgb: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
        if rgb.shape != (*IMAGE_SHAPE, 3):
            raise ValueError(f"PhenoBench ERFNet expects 1024 × 1024 RGB input, got {rgb.shape}")
        with torch.inference_mode():
            started = perf_counter()
            tensor = preprocess(rgb)
            prepared = perf_counter()
            logits = self.network(tensor)
            inferred = perf_counter()
            expected = (1, len(CLASS_NAMES), *IMAGE_SHAPE)
            if not isinstance(logits, torch.Tensor) or logits.shape != expected:
                raise ValueError(f"ERFNet must return logits with shape {expected}")
            if not torch.isfinite(logits).all():
                raise ValueError("ERFNet returned non-finite logits")
            prediction = logits.argmax(dim=1)[0].to(torch.uint8).numpy()
            decoded = perf_counter()
        return prediction, {
            "preprocessing": prepared - started,
            "inference": inferred - prepared,
            "postprocessing": decoded - inferred,
        }
