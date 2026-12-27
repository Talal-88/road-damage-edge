"""Show which parts of a photo led to the detections."""

from dataclasses import dataclass

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

from road_damage_edge.config import ModelConfig
from road_damage_edge.weights import ensure_weights

# Boxes of every size depend on this layer, and it still has a fine 40 x 40 grid.
HEAT_LAYER = 13


@dataclass(frozen=True)
class Heatmap:
    values: np.ndarray  # one value from 0 to 1 per pixel of the photo
    label: str  # damage type of the strongest box
    confidence: float  # of the strongest box, even when it is too weak to be reported


class Explainer:
    """Makes LayerCAM heatmaps: Grad-CAM, but with a separate weight for every position.

    Plain Grad-CAM averages the weights over the photo. That suits a network that names the whole
    photo, but a box only depends on a small part of it. See docs/heatmap.md for the comparison.
    """

    def __init__(self, model: YOLO, config: ModelConfig):
        if not isinstance(model.model, torch.nn.Module):
            raise ValueError(f"the heatmap needs a PyTorch model (.pt), not {config.weights}")
        self.config = config
        self.names = model.names
        self.network = model.model.float().eval()
        self._activation: torch.Tensor | None = None
        self.network.model[HEAT_LAYER].register_forward_hook(self._keep)

    @classmethod
    def from_config(cls, config: ModelConfig) -> "Explainer":
        ensure_weights(config.weights)
        return cls(YOLO(config.weights, task="detect"), config)

    def _keep(self, module: torch.nn.Module, inputs: tuple, output: torch.Tensor) -> None:
        self._activation = output

    def explain(self, image: np.ndarray, plain: bool = False) -> Heatmap:
        """Explain all boxes above the confidence limit, or the strongest one if there are none.

        "plain" gives the usual Grad-CAM, to compare with.
        """
        size = self.config.image_size
        # The same resizing as Ultralytics does for a detection.
        padded = LetterBox((size, size), auto=True, stride=32)(image=image)
        pixels = torch.from_numpy(padded[:, :, ::-1].copy()).permute(2, 0, 1)[None] / 255
        with torch.enable_grad():
            output = self.network(pixels.requires_grad_())
            output = output[0] if isinstance(output, list | tuple) else output
            scores = output[0, 4:]  # one row per damage type, one column per possible box
            strongest = scores.max().item()
            limit = min(self.config.confidence, strongest)
            target = torch.logit(scores[scores >= limit], eps=1e-6).sum()
            (gradient,) = torch.autograd.grad(target, self._activation)
        activation, self._activation = self._activation.detach(), None
        weights = gradient.mean((2, 3), keepdim=True) if plain else gradient.clamp(min=0)
        heat = (activation * weights).sum(1)[0].clamp(min=0).numpy()

        label = self.names[int(scores.argmax()) // scores.shape[1]]
        return Heatmap(_fit(heat, padded.shape[:2], image.shape[:2]), label, strongest)


def _fit(heat: np.ndarray, padded: tuple[int, int], photo: tuple[int, int]) -> np.ndarray:
    """Scale to 0 to 1, cut off the grey border and stretch to the size of the photo."""
    if heat.max() > 0:
        heat = heat / heat.max()
    heat = cv2.resize(heat, padded[::-1], interpolation=cv2.INTER_LINEAR)
    ratio = min(padded[0] / photo[0], padded[1] / photo[1])
    height, width = round(photo[0] * ratio), round(photo[1] * ratio)
    top, left = (padded[0] - height) // 2, (padded[1] - width) // 2
    heat = heat[top : top + height, left : left + width]
    return cv2.resize(heat, photo[::-1], interpolation=cv2.INTER_LINEAR)


def draw_heat(image: np.ndarray, heat: np.ndarray) -> np.ndarray:
    """Return a copy of the BGR photo with the important areas coloured."""
    colours = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    # Cold areas stay as they are, so the road remains visible.
    strength = 0.75 * np.sqrt(heat)[:, :, None]
    return (image * (1 - strength) + colours * strength).round().astype(np.uint8)
