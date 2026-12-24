"""LFW dataset with the Sprint 2 preprocessing (SPRINTS §4.1)."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms as T

from forget_me.utils.config import PATHS

CROP_BOX = (78, 70, 172, 195)  # left, top, right, bottom (94x125)
PADDED = 125
SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def _crop_pad_resize(image: Image.Image) -> Image.Image:
    left, top, right, bottom = CROP_BOX
    image = image.crop((left, top, right, bottom))
    pad_left = (PADDED - image.width) // 2
    pad_right = PADDED - image.width - pad_left
    image = ImageOps.expand(image, border=(pad_left, 0, pad_right, 0), fill=0)
    return image.resize((SIZE, SIZE), Image.BILINEAR)


def _eval_transform():
    return T.Compose([T.Lambda(_crop_pad_resize), T.ToTensor(), T.Normalize(MEAN, STD)])


def _train_transform():
    return T.Compose(
        [
            T.Lambda(_crop_pad_resize),
            T.RandomResizedCrop(SIZE, scale=(0.85, 1.0)),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(MEAN, STD),
        ]
    )


class LFWDataset(Dataset):
    """Reads one partition of the frozen split.

    The test partition is refused unless `allow_test=True`; only
    scripts/evaluate_runs.py may set it (SPRINTS §1.3).
    """

    def __init__(
        self,
        splits: dict,
        partition: str,
        train: bool = False,
        allow_test: bool = False,
        class_filter: set[int] | None = None,
    ):
        if partition == "test" and not allow_test:
            raise ValueError("test partition is read only by scripts/evaluate_runs.py")
        self.samples = [
            sample
            for sample in splits["samples"]
            if sample["partition"] == partition
            and (class_filter is None or sample["class_index"] in class_filter)
        ]
        self.transform = _train_transform() if train else _eval_transform()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        image = Image.open(PATHS.raw / sample["path"]).convert("RGB")
        return self.transform(image), sample["class_index"], sample["path"]


def load_splits(path: str | Path | None = None) -> dict:
    split_path = Path(path) if path else PATHS.splits / "splits.json"
    with split_path.open(encoding="utf-8") as fh:
        return json.load(fh)
