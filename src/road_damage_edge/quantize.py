"""Compress an ONNX model to 8-bit integers."""

import random
import re
import tempfile
from collections.abc import Iterable, Iterator
from pathlib import Path

import cv2
import numpy as np
import onnx
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

from road_damage_edge.detect import read_image

# The parts of the network that must stay in float.
# - The final box math mixes pixels (0 to 640) with scores (0 to 1). One 8-bit scale for both would
#   round every score to zero.
# - The last convolutions produce the scores and box edges, so rounding them hurts the most.
KEEP_FLOAT = re.compile(r"/model\.23/(?!cv[23]\.)|/model\.23/cv[23]\.\d/cv[23]\.\d\.2/")


class Photos(CalibrationDataReader):
    """Feeds photos to ONNX Runtime so it can measure the range of values in every layer."""

    def __init__(self, paths: Iterable[Path], input_name: str, image_size: int):
        self.batches = self._read(paths, input_name, image_size)

    @staticmethod
    def _read(paths: Iterable[Path], name: str, size: int) -> Iterator[dict[str, np.ndarray]]:
        for path in paths:
            yield {name: to_input(read_image(path), size)}

    def get_next(self) -> dict[str, np.ndarray] | None:
        return next(self.batches, None)


def to_input(image: np.ndarray, size: int) -> np.ndarray:
    """Turn a BGR photo into the network's input: one RGB image with values from 0 to 1."""
    resized = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
    return (resized[:, :, ::-1].transpose(2, 0, 1)[None] / 255).astype(np.float32)


def pick_photos(split_file: Path, count: int, seed: int) -> list[Path]:
    paths = [Path(line) for line in split_file.read_text(encoding="utf-8").splitlines() if line]
    return random.Random(seed).sample(paths, min(count, len(paths)))


def quantize(model: Path, output: Path, photos: list[Path]) -> None:
    """Write an INT8 version of an ONNX model, calibrated on the given photos."""
    if not photos:
        raise ValueError("quantization needs at least one photo")
    with tempfile.TemporaryDirectory() as folder:
        prepared = Path(folder) / "prepared.onnx"
        quant_pre_process(str(model), str(prepared))
        graph = onnx.load(prepared).graph
        keep_float = [node.name for node in graph.node if KEEP_FLOAT.match(node.name)]
        if not keep_float:
            raise ValueError(f"{model} is not an exported YOLO11 detector")
        network_input = graph.input[0]
        image_size = network_input.type.tensor_type.shape.dim[-1].dim_value
        output.parent.mkdir(parents=True, exist_ok=True)
        quantize_static(
            str(prepared),
            str(output),
            Photos(photos, network_input.name, image_size),
            quant_format=QuantFormat.QDQ,
            per_channel=True,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            # CPUs without VNNI add pairs of 8-bit products in 16 bits, which can overflow. Weights
            # with 7 bits of range cannot, and the accuracy loss is much smaller.
            reduce_range=True,
            calibrate_method=CalibrationMethod.MinMax,
            nodes_to_exclude=keep_float,
        )
