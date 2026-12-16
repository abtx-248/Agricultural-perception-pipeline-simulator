"""Backend selection shared by the image and replay commands."""

from pathlib import Path
from time import perf_counter


def add_backend_arguments(parser):
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--erfnet-source", type=Path)
    parser.add_argument("--onnx-model", type=Path, help="Exported ERFNet ONNX model")


def load_backend(parser, args):
    started = perf_counter()
    if args.onnx_model is not None:
        if args.checkpoint is not None or args.erfnet_source is not None:
            parser.error("--onnx-model is used separately from --checkpoint and --erfnet-source")
        from perception.onnx_cpu import ONNXERFNet

        backend = ONNXERFNet(args.onnx_model)
    else:
        if args.checkpoint is None or args.erfnet_source is None:
            parser.error("provide --onnx-model or both --checkpoint and --erfnet-source")
        from perception.erfnet import ERFNet

        backend = ERFNet(args.erfnet_source, args.checkpoint)
    backend.metadata["load_seconds"] = perf_counter() - started
    return backend
