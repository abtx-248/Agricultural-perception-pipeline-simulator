"""Export the verified PhenoBench ERFNet checkpoint as a single ONNX file."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from perception.phenobench import CLASS_NAMES, sha256

OPSET = 17


def export_model(source: Path, checkpoint: Path, output: Path) -> str:
    import onnx
    import torch

    from perception.erfnet import ERFNet

    backend = ERFNet(source, checkpoint)
    shape = backend.metadata["input_shape_nchw"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / "erfnet.onnx"
        with torch.no_grad():
            torch.onnx.export(
                backend.network, (torch.zeros(shape, dtype=torch.float32),), str(staged),
                input_names=["image"], output_names=["logits"],
                opset_version=OPSET, dynamo=False, external_data=False,
            )
        graph = onnx.load(staged)
        onnx.helper.set_model_props(graph, {
            "exporter": "torch.onnx.export (TorchScript, dynamo=False)",
            "torch_version": str(torch.__version__),
            "opset": str(OPSET),
            "class_order": ",".join(CLASS_NAMES),
            "checkpoint_sha256": backend.metadata["checkpoint_sha256"],
            "source_sha256": backend.metadata["source_sha256"],
        })
        onnx.checker.check_model(graph, full_check=True)
        onnx.save(graph, staged)
        digest = sha256(staged)
        staged.replace(output)
    return digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--erfnet-source", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        digest = export_model(args.erfnet_source, args.checkpoint, args.output)
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"error: {error}\n")
    print(f"Wrote {args.output} (opset {OPSET}, SHA-256 {digest})")
