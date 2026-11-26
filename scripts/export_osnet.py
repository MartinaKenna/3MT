"""Export non-finetuned OSNet weights to TensorRT engine.

Useful to ablate ReID fine-tuning.
"""

import logging
from argparse import ArgumentParser
from pathlib import Path

import torch
from boxmot.reid.core.runtime import ReID as BoxmotReID
from ultralytics.utils.export.engine import onnx2engine, torch2onnx

log = logging.getLogger(__name__)

# the engine accepts 1 to MAX_BATCH crops, and is tuned for MAX_BATCH / 2
MAX_BATCH = 64


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("weights", type=Path)
    return parser.parse_args()


if __name__ == "__main__":
    # Configure logger
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    log.setLevel(logging.INFO)

    args = parse_args()

    # --- Export to TensorRT

    backend = BoxmotReID(weights=args.weights, device="cuda:0", half=False).get_backend()
    model = backend.model.cpu().eval()
    height, width = backend.input_shape
    shape = (MAX_BATCH // 2, 3, height, width)

    onnx_path = args.weights.with_suffix(".onnx")
    torch2onnx(
        model,
        torch.zeros(shape),
        onnx_path,
        opset=17,
        input_names=["images"],
        output_names=["output"],
        dynamic={"images": {0: "batch"}, "output": {0: "batch"}},
    )
    engine_path = onnx2engine(onnx_path, args.weights.with_suffix(".engine"), quantize=16, dynamic=True, shape=shape)
    log.info("Exported %s", engine_path)
