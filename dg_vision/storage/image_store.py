from datetime import datetime
from pathlib import Path
import cv2
import numpy as np


def save_image(image: np.ndarray, folder: str | Path = "captures") -> Path:
    if image is None or image.size == 0:
        raise ValueError("No image to save")
    output = Path(folder)
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"capture_{datetime.now():%Y%m%d_%H%M%S_%f}.png"
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write image: {path}")
    return path
