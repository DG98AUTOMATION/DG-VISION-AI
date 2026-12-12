"""Classical machine-vision inspection helpers for measurements and geometry."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass
class RoiMetrics:
    width_px: int
    height_px: int
    area_px: int
    mean_intensity: float
    std_intensity: float
    foreground_ratio: float
    edge_density: float


def calibrate_scale(pixel_distance: float, real_distance: float) -> float:
    if pixel_distance <= 0 or real_distance <= 0:
        raise ValueError("Pixel and real distances must be positive")
    return float(real_distance) / float(pixel_distance)


def measure_distance(point_a: tuple[float, float], point_b: tuple[float, float],
                     units_per_pixel: float = 1.0) -> float:
    if units_per_pixel <= 0:
        raise ValueError("units_per_pixel must be positive")
    dx = float(point_b[0]) - float(point_a[0])
    dy = float(point_b[1]) - float(point_a[1])
    return float(np.hypot(dx, dy) * units_per_pixel)


def analyze_roi(image: np.ndarray, x: int, y: int, width: int, height: int,
                threshold: int = 127) -> RoiMetrics:
    if image is None or image.size == 0:
        raise ValueError("Input image is empty")
    if width <= 0 or height <= 0:
        raise ValueError("ROI width and height must be positive")
    image_height, image_width = image.shape[:2]
    x1, y1 = max(0, int(x)), max(0, int(y))
    x2, y2 = min(image_width, int(x + width)), min(image_height, int(y + height))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("ROI is outside the image")
    crop = image[y1:y2, x1:x2]
    gray = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, int(threshold), 255, cv2.THRESH_BINARY)
    edges = cv2.Canny(gray, 80, 160)
    pixels = gray.size
    return RoiMetrics(
        width_px=int(x2 - x1),
        height_px=int(y2 - y1),
        area_px=int((x2 - x1) * (y2 - y1)),
        mean_intensity=float(np.mean(gray)),
        std_intensity=float(np.std(gray)),
        foreground_ratio=float(np.count_nonzero(binary) / pixels),
        edge_density=float(np.count_nonzero(edges) / pixels),
    )


def find_contours(image: np.ndarray, threshold: int = 127,
                  min_area: float = 10.0) -> list[dict]:
    if image is None or image.size == 0:
        raise ValueError("Input image is empty")
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, int(threshold), 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    results = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < min_area:
            continue
        x, y, width, height = cv2.boundingRect(contour)
        results.append({
            "x": int(x), "y": int(y), "width": int(width), "height": int(height),
            "area": area, "perimeter": float(cv2.arcLength(contour, True)),
        })
    return sorted(results, key=lambda item: item["area"], reverse=True)


def match_template(image: np.ndarray, template: np.ndarray,
                   threshold: float = 0.8) -> dict | None:
    if image is None or template is None or image.size == 0 or template.size == 0:
        raise ValueError("Image and template must be non-empty")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    source = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    target = template if template.ndim == 2 else cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    if target.shape[0] > source.shape[0] or target.shape[1] > source.shape[1]:
        raise ValueError("Template cannot be larger than the source image")
    scores = cv2.matchTemplate(source, target, cv2.TM_CCOEFF_NORMED)
    _, maximum, _, location = cv2.minMaxLoc(scores)
    if not np.isfinite(maximum) or maximum < threshold:
        return None
    height, width = target.shape[:2]
    return {
        "x": int(location[0]), "y": int(location[1]),
        "width": int(width), "height": int(height), "score": float(maximum),
    }


def rectify_perspective(image: np.ndarray, points: list[tuple[float, float]],
                        width: int, height: int) -> np.ndarray:
    if image is None or image.size == 0:
        raise ValueError("Input image is empty")
    if len(points) != 4 or width < 2 or height < 2:
        raise ValueError("Four points and output dimensions of at least 2 are required")
    source = np.asarray(points, dtype=np.float32)
    if source.shape != (4, 2) or not np.isfinite(source).all():
        raise ValueError("Perspective points must be four finite x/y pairs")
    destination = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(source, destination)
    return cv2.warpPerspective(image, matrix, (int(width), int(height)))


def metrics_to_dict(metrics: RoiMetrics) -> dict:
    return asdict(metrics)
