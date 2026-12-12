import numpy as np
import pytest

from dg_vision.ai.inference import OnnxDetectionEngine, annotate_detections


class FakeTensor:
    def __init__(self, name, shape):
        self.name = name
        self.shape = shape


class FakeSession:
    def __init__(self, output):
        self.output = output

    def get_inputs(self):
        return [FakeTensor("images", [1, 3, 640, 640])]

    def get_outputs(self):
        return [FakeTensor("output", [1, 5, 1])]

    def run(self, names, feeds):
        tensor = feeds["images"]
        assert tensor.shape == (1, 3, 640, 640)
        assert tensor.dtype == np.float32
        return [self.output]


def test_yolov8_output_decodes_detection():
    # [1, 5, 1]: center x/y, width/height, one class score.
    output = np.array([[[320.0], [320.0], [160.0], [160.0], [0.91]]], dtype=np.float32)
    engine = OnnxDetectionEngine("fake.onnx", labels=["defect"], session=FakeSession(output))
    result = engine.predict(np.zeros((320, 640, 3), dtype=np.uint8))
    assert len(result.detections) == 1
    detection = result.detections[0]
    assert detection.label == "defect"
    assert detection.confidence == pytest.approx(0.91)
    assert (detection.x1, detection.y1, detection.x2, detection.y2) == (240, 80, 400, 240)
    assert result.image_width == 640
    assert result.image_height == 320


def test_low_confidence_detection_is_filtered():
    output = np.array([[[320.0], [320.0], [160.0], [160.0], [0.1]]], dtype=np.float32)
    engine = OnnxDetectionEngine("fake.onnx", session=FakeSession(output))
    assert engine.predict(np.zeros((640, 640, 3), dtype=np.uint8)).detections == []


def test_empty_image_rejected():
    engine = OnnxDetectionEngine("fake.onnx", session=FakeSession(np.zeros((1, 5, 1))))
    with pytest.raises(ValueError):
        engine.predict(np.array([]))


def test_annotation_does_not_modify_source():
    from dg_vision.ai.inference import Detection
    image = np.zeros((50, 50, 3), dtype=np.uint8)
    annotated = annotate_detections(image, [Detection(0, "part", 0.9, 5, 5, 30, 30)])
    assert annotated.shape == image.shape
    assert not np.array_equal(annotated, image)
    assert np.count_nonzero(image) == 0
