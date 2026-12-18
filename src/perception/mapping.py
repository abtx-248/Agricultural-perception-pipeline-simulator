"""Planar camera projection for a synthetic, calibrated ground surface."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Pose:
    x: float
    y: float = 0.0
    yaw: float = 0.0

    def to_world(self, point: tuple[float, float]) -> tuple[float, float]:
        forward, lateral = point
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        return (float(self.x + c * forward - s * lateral),
                float(self.y + s * forward + c * lateral))


@dataclass(frozen=True)
class Calibration:
    """Homography from pixel centers (column, row) to vehicle (forward, lateral) meters."""

    width: int
    height: int
    homography: np.ndarray

    def __post_init__(self):
        matrix = np.asarray(self.homography, dtype=np.float64)
        if (self.width < 2 or self.height < 2 or matrix.shape != (3, 3)
                or not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) != 3):
            raise ValueError("Invalid camera calibration")
        corners = np.array([[0, 0, 1], [self.width - 1, 0, 1],
                            [0, self.height - 1, 1], [self.width - 1, self.height - 1, 1]])
        denominators = corners @ matrix[2]
        if np.min(np.abs(denominators)) < 1e-12 or np.min(denominators) < 0 < np.max(denominators):
            raise ValueError("Camera footprint crosses the homography horizon")
        object.__setattr__(self, "homography", matrix)

    def project(self, column: float, row: float, pose: Pose) -> tuple[float, float]:
        if not (0 <= column <= self.width - 1 and 0 <= row <= self.height - 1):
            raise ValueError("Pixel is outside the calibrated footprint")
        point = self.homography @ [column, row, 1.0]
        return pose.to_world((point[0] / point[2], point[1] / point[2]))


def centers(mask: np.ndarray, class_id: int, min_area: int):
    """Yield component centroids; truncated components cannot provide reliable centers."""
    count, _, stats, centroids = cv2.connectedComponentsWithStats(
        (mask == class_id).astype(np.uint8), connectivity=8,
    )
    height, width = mask.shape
    for index in range(1, count):
        left, top, w, h, area = stats[index]
        if area >= min_area and left > 0 and top > 0 and left + w < width and top + h < height:
            yield tuple(float(value) for value in centroids[index])
