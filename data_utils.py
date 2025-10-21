"""Utility helpers for image dataset preparation and preprocessing."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

DEFAULT_CLASSES: Tuple[str, ...] = ("car", "motorbike")


@dataclass(frozen=True)
class DatasetSplit:
    """Container for train/test arrays."""

    x_train: np.ndarray
    x_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray

    def as_tuple(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return the contents as a tuple compatible with ``np.save``."""

        return self.x_train, self.x_test, self.y_train, self.y_test


def _load_image(path: Path, image_size: int, normalize: bool) -> np.ndarray:
    """Load a single image file and convert it into an array."""

    with Image.open(path) as image:
        image = image.convert("RGB")
        image = image.resize((image_size, image_size))
        array = np.asarray(image, dtype=np.float32)
    if normalize:
        array /= 255.0
    return array


def collect_images(
    classes: Sequence[str],
    image_size: int,
    normalize: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Collect images stored in ``<class>/<filename>.jpg`` into arrays.

    Parameters
    ----------
    classes:
        Iterable containing the class directory names.  The order determines the
        label indices assigned to the images.
    image_size:
        Target width/height in pixels.
    normalize:
        Whether to divide the pixel values by ``255`` to map them into the
        ``[0, 1]`` range.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        ``X`` (image tensors) and ``y`` (class indices).
    """

    images: list[np.ndarray] = []
    labels: list[int] = []

    for index, class_label in enumerate(classes):
        class_dir = Path(class_label)
        for image_path in sorted(class_dir.glob("*.jpg")):
            images.append(_load_image(image_path, image_size, normalize))
            labels.append(index)

    if not images:
        raise FileNotFoundError(
            "No images were found for the configured classes. "
            "Ensure that directories exist and contain '.jpg' files."
        )

    return np.asarray(images), np.asarray(labels)


def split_dataset(
    X: np.ndarray,
    y: np.ndarray,
    *,
    test_size: float = 0.25,
    random_state: int | None = None,
) -> DatasetSplit:
    """Split the dataset into train/test partitions."""

    stratify = y if len(np.unique(y)) > 1 else None
    x_train, x_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )
    return DatasetSplit(x_train, x_test, y_train, y_test)


def save_dataset(path: str | Path, dataset: DatasetSplit) -> None:
    """Persist the dataset split to ``.npy`` format."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, dataset.as_tuple())


def prepare_dataset(
    *,
    classes: Sequence[str] = DEFAULT_CLASSES,
    image_size: int,
    normalize: bool,
    output_path: str | Path,
    test_size: float = 0.25,
    random_state: int | None = None,
) -> DatasetSplit:
    """Build, split and store a dataset returning the in-memory split."""

    X, y = collect_images(classes, image_size=image_size, normalize=normalize)
    dataset = split_dataset(X, y, test_size=test_size, random_state=random_state)
    save_dataset(output_path, dataset)
    return dataset


def load_saved_dataset(path: str | Path) -> DatasetSplit:
    """Load a dataset that was saved via :func:`save_dataset`."""

    x_train, x_test, y_train, y_test = np.load(path, allow_pickle=True)
    return DatasetSplit(x_train, x_test, y_train, y_test)


def prepare_image_for_inference(
    image_path: str | Path,
    *,
    image_size: int,
    normalize: bool = True,
) -> np.ndarray:
    """Prepare an image for inference, returning a ``(1, H, W, 3)`` array."""

    array = _load_image(Path(image_path), image_size=image_size, normalize=normalize)
    return np.expand_dims(array, axis=0)
