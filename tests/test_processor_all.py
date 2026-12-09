import numpy as np
import pytest

from dg_vision.core.processor import SUPPORTED_OPERATIONS, process_image


@pytest.mark.parametrize("operation", SUPPORTED_OPERATIONS)
def test_every_supported_operation_returns_nonempty_image(operation):
    image = np.zeros((80, 120, 3), dtype=np.uint8)
    result = process_image(image, operation)
    assert result is not None
    assert result.size > 0
    assert result.shape[:2] == image.shape[:2]


def test_processing_rejects_empty_input():
    with pytest.raises(ValueError, match="empty"):
        process_image(np.array([], dtype=np.uint8), "Grayscale")


def test_processing_rejects_unknown_operation():
    with pytest.raises(ValueError, match="Unsupported"):
        process_image(np.zeros((10, 10), dtype=np.uint8), "NotAnOperation")
