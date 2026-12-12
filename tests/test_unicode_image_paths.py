import cv2
import numpy as np

from dg_vision.storage.image_store import load_image, write_image


def test_unicode_image_path_round_trip(tmp_path):
    image = np.zeros((37, 53, 3), dtype=np.uint8)
    image[:, :20] = (15, 120, 240)
    path = tmp_path / "Ảnh kiểm tra_日本語.png"

    write_image(path, image)
    loaded = load_image(path)

    assert path.exists()
    assert loaded is not None
    assert loaded.shape == image.shape
    assert np.array_equal(loaded, image)


def test_load_missing_image_returns_none(tmp_path):
    assert load_image(tmp_path / "khong-ton-tai.png") is None


def test_write_image_rejects_empty_image(tmp_path):
    import pytest

    with pytest.raises(ValueError):
        write_image(tmp_path / "empty.png", np.array([]))
