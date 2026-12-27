"""Check the heatmaps: hide the hottest part of a photo and see whether the detection goes away."""

import cv2
import numpy as np

from road_damage_edge.config import Config
from road_damage_edge.data.splits import pick_photos, read_split
from road_damage_edge.detect import Detector, read_image
from road_damage_edge.explain import Explainer
from road_damage_edge.review import WEAKEST_BOX

# Share of the photo that is hidden.
HIDDEN = 0.1


def blur(image: np.ndarray) -> np.ndarray:
    """Blur until nothing can be recognised."""
    return cv2.GaussianBlur(image, (0, 0), image.shape[1] / 25)


def hide(image: np.ndarray, blurred: np.ndarray, heat: np.ndarray) -> np.ndarray:
    """Take the hottest pixels from the blurred copy."""
    count = round(heat.size * HIDDEN)
    hottest = np.argpartition(heat, -count, axis=None)[-count:]
    result = image.copy()
    result.reshape(-1, 3)[hottest] = blurred.reshape(-1, 3)[hottest]
    return result


def score_heatmaps(config: Config, photos: int, split: str = "test") -> dict:
    """Average drop in confidence of the strongest box, from 0 (no change) to 1 (gone)."""
    explainer = Explainer.from_config(config.model)
    # Weak boxes count too, so a detection only counts as gone when nothing is left.
    detector = Detector.from_config(config.model.model_copy(update={"confidence": WEAKEST_BOX}))
    drops: dict[str, list[float]] = {"heatmap": [], "grad_cam": [], "other_photo": []}
    previous = None
    for path in pick_photos(read_split(config.data.root, split), photos, seed=0):
        image = read_image(path)
        found = detector.detect(image)
        if not found or found[0].confidence < config.model.confidence:
            continue
        heat = explainer.explain(image).values
        if previous is not None:
            maps = {
                "heatmap": heat,
                "grad_cam": explainer.explain(image, plain=True).values,
                # Damage is often in the same area, so this is harder to beat than a random spot.
                "other_photo": cv2.resize(previous, image.shape[1::-1]),
            }
            blurred = blur(image)
            for name, values in maps.items():
                left = max(
                    (
                        box.confidence
                        for box in detector.detect(hide(image, blurred, values))
                        if box.label == found[0].label
                    ),
                    default=0.0,
                )
                drops[name].append(1 - left / found[0].confidence)
        previous = heat
    if not drops["heatmap"]:
        raise ValueError("too few photos with a detection")
    return {
        "split": split,
        "photos": len(drops["heatmap"]),
        "hidden_share": HIDDEN,
        "mean_drop": {name: round(float(np.mean(values)), 3) for name, values in drops.items()},
    }


def table(report: dict) -> str:
    names = {
        "heatmap": "Our heatmap (LayerCAM)",
        "grad_cam": "Plain Grad-CAM",
        "other_photo": "Heatmap of another photo",
    }
    lines = ["| Hidden area | Drop in confidence |", "|---|---|"]
    lines += [f"| {names[name]} | {drop:.0%} |" for name, drop in report["mean_drop"].items()]
    return "\n".join(lines)
