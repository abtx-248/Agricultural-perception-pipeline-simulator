"""Read and validate one PhenoBench image/mask pair."""

from hashlib import file_digest
from pathlib import Path

import cv2
import numpy as np

CLASS_NAMES = ("background", "crop", "weed")
IGNORE = 255


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def remap_mask(raw: np.ndarray) -> np.ndarray:
    if raw.ndim != 2 or not np.issubdtype(raw.dtype, np.integer):
        raise ValueError("Semantic mask must be a single-channel integer image")
    unknown = np.setdiff1d(np.unique(raw), (0, 1, 2, 3, 4, IGNORE))
    if unknown.size:
        raise ValueError(f"Unknown semantic mask labels: {unknown.tolist()}")
    labels = raw.astype(np.uint8)
    labels[raw == 3] = 1
    labels[raw == 4] = 2
    return labels


def read_pair(image_path: Path, mask_path: Path) -> tuple[np.ndarray, np.ndarray]:
    for path in (image_path, mask_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing input file: {path}")
    if image_path.stem != mask_path.stem:
        raise ValueError("PhenoBench image and semantic mask must have the same sample ID")
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f"Could not decode image: {image_path}")
    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise ValueError(f"Could not decode semantic mask: {mask_path}")
    if mask.shape != image.shape[:2]:
        raise ValueError(f"Mask shape {mask.shape} must match image pixels {image.shape[:2]}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB), remap_mask(mask)
