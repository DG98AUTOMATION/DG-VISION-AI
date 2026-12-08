import numpy as np
from dg_vision.core.processor import process_image


def test_grayscale_output_is_2d():
    image = np.zeros((20, 30, 3), dtype=np.uint8)
    result = process_image(image, "Grayscale")
    assert result.shape == (20, 30)


def test_threshold_output_values():
    image = np.zeros((20, 30, 3), dtype=np.uint8)
    result = process_image(image, "Threshold")
    assert result.shape == (20, 30)
    assert set(np.unique(result)).issubset({0, 255})


def test_blur_keeps_dimensions():
    image = np.zeros((20, 30, 3), dtype=np.uint8)
    result = process_image(image, "Gaussian Blur")
    assert result.shape == (20, 30)
