import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from dg_vision.core.models import Roi
from dg_vision.ui.main_window import MainWindow


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


def test_main_window_initializes(qapp):
    window = MainWindow()
    try:
        assert window.centralWidget() is not None
        assert window.windowTitle() == "DG Vision Studio AI"
        assert window.canvas is not None
        assert hasattr(window, "read_plc_words")
        assert hasattr(window, "start_genicam_camera")
        assert hasattr(window, "prepare_dataset")
        assert hasattr(window, "export_diagnostics_dialog")
    finally:
        window.close()


def test_processing_updates_canvas_without_dialog(qapp):
    window = MainWindow()
    try:
        image = np.zeros((64, 96, 3), dtype=np.uint8)
        window.source_image = image
        window.apply_processing("Grayscale")
        assert window.current_image is not None
        assert window.current_image.shape == (64, 96)
        assert window.canvas.image.shape == (64, 96)
    finally:
        window.close()


def test_roi_list_is_reflected_in_panel(qapp):
    window = MainWindow()
    try:
        window.canvas.set_image(np.zeros((100, 100, 3), dtype=np.uint8))
        window.canvas.set_rois([Roi("Inspection", 10, 12, 30, 25)])
        window.refresh_roi_label()
        assert "Inspection" in window.roi_label.text()
        assert "30x25" in window.roi_label.text()
    finally:
        window.close()
