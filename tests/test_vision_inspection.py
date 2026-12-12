import numpy as np
import pytest

from dg_vision.vision.inspection import (
    analyze_roi, calibrate_scale, find_contours, match_template,
    measure_distance, rectify_perspective,
)


def test_calibration_and_measurement():
    scale = calibrate_scale(100, 25)
    assert scale == pytest.approx(0.25)
    assert measure_distance((0, 0), (3, 4), scale) == pytest.approx(1.25)


def test_roi_metrics_clip_to_image_bounds():
    image = np.full((40, 50, 3), 200, dtype=np.uint8)
    metrics = analyze_roi(image, 40, 30, 30, 30)
    assert metrics.width_px == 10
    assert metrics.height_px == 10
    assert metrics.area_px == 100
    assert metrics.foreground_ratio == 1.0


def test_contour_measurement_detects_rectangle():
    image = np.zeros((100, 120), dtype=np.uint8)
    image[20:60, 30:80] = 255
    contours = find_contours(image, min_area=10)
    assert len(contours) == 1
    assert contours[0]["width"] == 50
    assert contours[0]["height"] == 40


def test_template_match_finds_known_patch():
    image = np.zeros((60, 80), dtype=np.uint8)
    template = np.array([[0, 50, 100], [150, 200, 250]], dtype=np.uint8)
    image[15:17, 22:25] = template
    result = match_template(image, template, threshold=0.9)
    assert result is not None
    assert (result["x"], result["y"]) == (22, 15)


def test_perspective_rectification_output_size():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    result = rectify_perspective(image, [(10, 10), (80, 10), (80, 80), (10, 80)], 140, 90)
    assert result.shape == (90, 140, 3)


def test_invalid_scale_rejected():
    with pytest.raises(ValueError):
        calibrate_scale(0, 10)
