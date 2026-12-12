from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


def load_image(path: str | Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    """Read image paths safely on Windows, including Vietnamese/non-ASCII names."""
    source = Path(path)
    try:
        encoded = np.fromfile(str(source), dtype=np.uint8)
    except OSError:
        return None
    if encoded.size == 0:
        return None
    return cv2.imdecode(encoded, flags)


def write_image(path: str | Path, image: np.ndarray) -> Path:
    """Write image paths safely on Windows, including Vietnamese/non-ASCII names."""
    if image is None or image.size == 0:
        raise ValueError("No image to save")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    extension = target.suffix or ".png"
    ok, encoded = cv2.imencode(extension, image)
    if not ok:
        raise OSError(f"Unsupported image format: {extension}")
    try:
        encoded.tofile(str(target))
    except OSError as exc:
        raise OSError(f"Could not write image: {target}") from exc
    return target


def save_image(image: np.ndarray, folder: str | Path = "captures") -> Path:
    if image is None or image.size == 0:
        raise ValueError("No image to save")
    output = Path(folder)
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"capture_{datetime.now():%Y%m%d_%H%M%S_%f}.png"
    return write_image(path, image)
