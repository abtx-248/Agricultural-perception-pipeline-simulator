"""Run the fixed-shape ERFNet ONNX graph on the CPU."""

from pathlib import Path
from time import perf_counter

import numpy as np
import onnxruntime as ort

from perception.phenobench import CLASS_NAMES, sha256

IMAGE_SHAPE = (1024, 1024)
TENSOR_SHAPE = (1, 3, *IMAGE_SHAPE)
INPUT_NAME = "image"
OUTPUT_NAME = "logits"
PREPROCESSING = "RGB / 255, per-image channel mean and sample standard deviation"


def preprocess(rgb: np.ndarray) -> np.ndarray:
    if rgb.shape != (*IMAGE_SHAPE, 3) or rgb.dtype != np.uint8:
        raise ValueError("ONNX ERFNet expects a 1024 × 1024 RGB uint8 image")
    channels = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) / 255
    mean = channels.mean(axis=(1, 2), keepdims=True)
    deviation = channels.std(axis=(1, 2), ddof=1, keepdims=True)
    return ((channels - mean) / (deviation + np.float32(1e-17)))[None]


class ONNXERFNet:
    def __init__(self, path: Path):
        digest = sha256(path)
        try:
            self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        except Exception as error:
            raise ValueError(f"Could not load ONNX model {path}: {error}") from error

        for nodes, name in ((self.session.get_inputs(), INPUT_NAME),
                            (self.session.get_outputs(), OUTPUT_NAME)):
            if len(nodes) != 1 or (nodes[0].name, nodes[0].type, tuple(nodes[0].shape)) != (
                name, "tensor(float)", TENSOR_SHAPE,
            ):
                raise ValueError(f"ONNX model must have one float32 {name} tensor of shape {TENSOR_SHAPE}")

        metadata = self.session.get_modelmeta().custom_metadata_map
        if metadata.get("class_order") != ",".join(CLASS_NAMES):
            raise ValueError("ONNX model must declare class order background,crop,weed")
        self.metadata = {
            "name": "phenobench-erfnet-onnx",
            "device": "cpu",
            "provider": self.session.get_providers()[0],
            "onnxruntime_version": ort.__version__,
            "model_sha256": digest,
            "input_shape_nchw": list(TENSOR_SHAPE),
            "preprocessing": PREPROCESSING,
            "class_order": CLASS_NAMES,
            **{key: metadata.get(key) for key in (
                "exporter", "torch_version", "opset", "checkpoint_sha256", "source_sha256",
            )},
        }

    def logits(self, tensor: np.ndarray) -> np.ndarray:
        return self.session.run([OUTPUT_NAME], {INPUT_NAME: tensor})[0]

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        prediction, _ = self.predict_timed(rgb)
        return prediction

    def predict_timed(self, rgb: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
        started = perf_counter()
        tensor = preprocess(rgb)
        prepared = perf_counter()
        logits = self.logits(tensor)
        inferred = perf_counter()
        if not np.isfinite(logits).all():
            raise ValueError("ONNX ERFNet returned non-finite logits")
        prediction = logits.argmax(axis=1)[0].astype(np.uint8)
        return prediction, {
            "preprocessing": prepared - started,
            "inference": inferred - prepared,
            "postprocessing": perf_counter() - inferred,
        }
