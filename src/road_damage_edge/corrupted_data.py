"""Feed corrupted photos to Ultralytics during training."""

import numpy as np
from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.detect import DetectionTrainer

from road_damage_edge.corrupt import CORRUPTIONS, corrupt

# Level 3 is left out on purpose. It tests whether the gain carries over to worse conditions.
TRAINING_LEVELS = (1, 2)


class RandomlyCorrupted(YOLODataset):
    """Corrupts a random share of the photos as they are loaded."""

    share: float

    def _load_source(self, i: int) -> np.ndarray:
        image = super()._load_source(i)
        # Ultralytics seeds np.random in every loader process, so runs are repeatable.
        if np.random.random() >= self.share:
            return image
        kind = np.random.choice(list(CORRUPTIONS))
        level = int(np.random.choice(TRAINING_LEVELS))
        # A random name gives a new blur direction or glare position each time.
        return corrupt(image, kind, level, str(np.random.randint(2**31)))


class RobustTrainer(DetectionTrainer):
    """Trains on partly corrupted photos. Validation photos stay clean."""

    def __init__(self, *args, share: float, **kwargs):
        self.share = share
        super().__init__(*args, **kwargs)

    def build_dataset(self, img_path, mode="train", batch=None):
        dataset = super().build_dataset(img_path, mode, batch)
        if mode == "train":
            # Ultralytics picks the dataset class itself, so change it afterwards.
            dataset.__class__ = RandomlyCorrupted
            dataset.share = self.share
        return dataset
