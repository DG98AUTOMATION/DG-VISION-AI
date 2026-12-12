import cv2
import numpy as np
import pytest
from PySide6.QtWidgets import QFileDialog

from dg_vision.ui.main_window import MainWindow


@pytest.fixture
def sample_image(tmp_path):
    image = np.zeros((80, 120, 3), dtype=np.uint8)
    image[:, :60] = (20, 100, 220)
    path = tmp_path / "sample.png"
    assert cv2.imwrite(str(path), image)
    return image, path


def test_open_image_through_file_dialog(qapp, monkeypatch, sample_image):
    expected, path = sample_image
    monkeypatch.setattr(
        QFileDialog, "getOpenFileName",
        lambda *args, **kwargs: (str(path), "Images (*.png)")
    )
    window = MainWindow()
    try:
        window.open_image()
        assert window.source_image is not None
        assert np.array_equal(window.source_image, expected)
        assert window.current_image.shape == expected.shape
        assert path.name in window.statusBar().currentMessage()
    finally:
        window.close()


def test_save_result_through_file_dialog(qapp, monkeypatch, tmp_path):
    path = tmp_path / "saved-result.png"
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName",
        lambda *args, **kwargs: (str(path), "PNG (*.png)")
    )
    window = MainWindow()
    try:
        image = np.full((40, 60, 3), 145, dtype=np.uint8)
        window._display(image)
        window.save_result()
        saved = cv2.imread(str(path))
        assert saved is not None
        assert np.array_equal(saved, image)
        assert "Saved:" in window.statusBar().currentMessage()
    finally:
        window.close()


def test_open_image_cancel_does_not_clear_current_image(qapp, monkeypatch):
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: ("", ""))
    window = MainWindow()
    try:
        image = np.full((20, 30, 3), 90, dtype=np.uint8)
        window.source_image = image.copy()
        window._display(image)
        window.open_image()
        assert np.array_equal(window.current_image, image)
    finally:
        window.close()


def test_save_result_cancel_is_safe(qapp, monkeypatch):
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: ("", ""))
    window = MainWindow()
    try:
        window._display(np.zeros((20, 30, 3), dtype=np.uint8))
        window.save_result()
        assert window.current_image is not None
    finally:
        window.close()
