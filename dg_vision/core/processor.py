import cv2
import numpy as np

SUPPORTED_OPERATIONS = ["Original", "Grayscale", "Gaussian Blur", "Threshold", "Canny"]


def process_image(image: np.ndarray, operation: str) -> np.ndarray:
    if image is None or image.size == 0:
        raise ValueError("Input image is empty")
    if operation == "Original":
        return image.copy()
    if operation == "Grayscale":
        if image.ndim == 2:
            return image.copy()
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if operation == "Gaussian Blur":
        return cv2.GaussianBlur(gray, (5, 5), 0)
    if operation == "Threshold":
        _, result = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        return result
    if operation == "Canny":
        return cv2.Canny(gray, 80, 160)
    raise ValueError(f"Unsupported operation: {operation}")
