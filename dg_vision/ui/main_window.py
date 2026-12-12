import logging
from pathlib import Path

from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QFormLayout, QLabel, QMainWindow, QMessageBox,
    QPushButton, QSpinBox, QStatusBar, QToolBar, QVBoxLayout, QHBoxLayout,
    QWidget,
)

from dg_vision.ai.inference import OnnxDetectionEngine, annotate_detections
from dg_vision.ai.model_registry import ModelRegistry
from dg_vision.camera.opencv_camera import OpenCVCamera
from dg_vision.camera.worker import CameraWorker
from dg_vision.core.models import Recipe, Roi
from dg_vision.core.processor import SUPPORTED_OPERATIONS, process_image
from dg_vision.core.recipe_store import load_recipe, save_recipe
from dg_vision.storage.image_store import load_image, save_image, write_image
from dg_vision.ui.image_canvas import ImageCanvas

log = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("DG Vision Studio AI")
        self.resize(1280, 800)
        self.current_image = None
        self.source_image = None
        self.rois: list[Roi] = []
        self.worker: CameraWorker | None = None
        self.model_registry = ModelRegistry()
        self.ai_engine: OnnxDetectionEngine | None = None
        self.ai_model_name: str | None = None
        self._build_ui()

    def _build_ui(self):
        toolbar = QToolBar("Main")
        self.addToolBar(toolbar)
        actions = [
            ("Open Image", self.open_image),
            ("Save Result", self.save_result),
            ("Start Camera", self.start_camera),
            ("Stop Camera", self.stop_camera),
            ("Capture", self.capture_frame),
            ("Save Recipe", self.save_recipe_dialog),
            ("Load Recipe", self.load_recipe_dialog),
            ("Load AI Model", self.load_ai_model),
            ("Run AI", self.run_ai_inference),
        ]
        for label, callback in actions:
            action = QAction(label, self)
            action.triggered.connect(callback)
            toolbar.addAction(action)

        central = QWidget()
        root = QHBoxLayout(central)
        self.canvas = ImageCanvas()
        self.canvas.roi_changed.connect(self.refresh_roi_label)
        root.addWidget(self.canvas, 1)

        side = QWidget()
        side.setFixedWidth(270)
        panel = QVBoxLayout(side)
        panel.addWidget(QLabel("<b>IMAGE PROCESSING</b>"))
        self.operation = QComboBox()
        self.operation.addItems(SUPPORTED_OPERATIONS)
        self.operation.currentTextChanged.connect(self.apply_processing)
        panel.addWidget(self.operation)

        panel.addWidget(QLabel("<b>CAMERA</b>"))
        form = QFormLayout()
        self.camera_index = QSpinBox()
        self.camera_index.setRange(0, 16)
        self.camera_index.setValue(0)
        form.addRow("Device index", self.camera_index)
        panel.addLayout(form)

        panel.addWidget(QLabel("<b>REGIONS OF INTEREST</b>"))
        draw_roi = QPushButton("Draw ROI (drag)")
        draw_roi.clicked.connect(self.prepare_roi)
        panel.addWidget(draw_roi)
        remove_roi = QPushButton("Remove Last ROI")
        remove_roi.clicked.connect(self.remove_roi)
        panel.addWidget(remove_roi)
        self.roi_label = QLabel("No ROI")
        self.roi_label.setWordWrap(True)
        panel.addWidget(self.roi_label)
        panel.addStretch(1)

        root.addWidget(side)
        self.setCentralWidget(central)
        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("Ready")

    def _display(self, image):
        self.current_image = image.copy()
        self.canvas.set_image(self.current_image)
        self.canvas.set_rois(self.rois)

    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open image", "", "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)"
        )
        if not path:
            return
        image = load_image(path)
        if image is None:
            QMessageBox.warning(self, "Open image", "Cannot read this image file.")
            return
        self.source_image = image
        self.operation.setCurrentText("Original")
        self._display(image)
        self.statusBar().showMessage(f"Opened: {Path(path).name}")

    def apply_processing(self, operation):
        if self.source_image is None:
            return
        try:
            self._display(process_image(self.source_image, operation))
            self.statusBar().showMessage(f"Processing: {operation}")
        except Exception as exc:
            log.exception("Image processing failed")
            QMessageBox.critical(self, "Processing error", str(exc))

    def save_result(self):
        if self.current_image is None:
            QMessageBox.information(self, "Save result", "There is no image to save.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save result", "result.png", "PNG (*.png);;JPEG (*.jpg *.jpeg)"
        )
        if path:
            try:
                write_image(path, self.current_image)
                self.statusBar().showMessage(f"Saved: {path}")
            except Exception as exc:
                log.exception("Could not save result image")
                QMessageBox.warning(self, "Save result", str(exc))

    def start_camera(self):
        if self.worker is not None and self.worker.isRunning():
            return
        camera = OpenCVCamera(index=self.camera_index.value())
        self.worker = CameraWorker(camera, self)
        self.worker.frame_ready.connect(self.on_camera_frame)
        self.worker.camera_error.connect(self.on_camera_error)
        self.worker.start()
        self.statusBar().showMessage("Starting camera...")

    def on_camera_frame(self, frame):
        self.source_image = frame.copy()
        self._display(process_image(frame, self.operation.currentText()))

    def on_camera_error(self, message):
        self.statusBar().showMessage("Camera error")
        QMessageBox.warning(self, "Camera", message)

    def stop_camera(self):
        if self.worker is not None:
            worker = self.worker
            worker.stop()
            if not worker.isRunning():
                self.worker = None
        self.statusBar().showMessage("Camera stopped")

    def capture_frame(self):
        if self.source_image is None:
            QMessageBox.information(self, "Capture", "No camera frame available.")
            return
        try:
            path = save_image(self.source_image)
            self.statusBar().showMessage(f"Captured: {path}")
        except Exception as exc:
            QMessageBox.critical(self, "Capture error", str(exc))

    def prepare_roi(self):
        if self.source_image is None:
            QMessageBox.information(self, "ROI", "Open an image or start the camera first.")
            return
        self.statusBar().showMessage(
            "Drag on an empty image area to draw ROI; drag inside an ROI to move it; "
            "drag its yellow corner to resize."
        )

    def refresh_roi_label(self):
        self.rois = self.canvas.rois
        self.roi_label.setText("\n".join(
            f"{r.name}: ({r.x}, {r.y}) {r.width}x{r.height}" for r in self.rois
        ) or "No ROI")

    def remove_roi(self):
        if self.rois:
            self.rois.pop()
            self.canvas.set_rois(self.rois)
            self.refresh_roi_label()

    def _recipe(self):
        return Recipe(
            name="Default",
            operation=self.operation.currentText(),
            camera_index=self.camera_index.value(),
            rois=self.rois.copy(),
        )

    def save_recipe_dialog(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save recipe", "default_recipe.json", "Recipe (*.json)"
        )
        if path:
            try:
                save_recipe(self._recipe(), path)
                self.statusBar().showMessage(f"Recipe saved: {path}")
            except Exception as exc:
                QMessageBox.critical(self, "Recipe", str(exc))

    def load_recipe_dialog(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Load recipe", "", "Recipe (*.json)"
        )
        if not path:
            return
        try:
            recipe = load_recipe(path)
            self.operation.setCurrentText(recipe.operation)
            self.camera_index.setValue(recipe.camera_index)
            self.rois = recipe.rois
            self.canvas.set_rois(self.rois)
            self.refresh_roi_label()
            self.statusBar().showMessage(f"Recipe loaded: {recipe.name}")
            self.apply_processing(self.operation.currentText())
        except Exception as exc:
            QMessageBox.critical(self, "Recipe", str(exc))

    def load_ai_model(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Load ONNX model", "", "ONNX model (*.onnx)"
        )
        if not path:
            return
        try:
            labels_path = Path(path).with_suffix(".labels.txt")
            info = self.model_registry.register(
                path, labels_path=labels_path if labels_path.is_file() else None
            )
            self.ai_engine = OnnxDetectionEngine(
                self.model_registry.resolve(info),
                confidence=info.confidence,
                iou_threshold=info.iou_threshold,
            )
            self.ai_model_name = info.name
            self.statusBar().showMessage(f"AI model loaded: {info.name}")
        except Exception as exc:
            log.exception("Could not load ONNX model")
            QMessageBox.critical(self, "AI model", str(exc))

    def run_ai_inference(self):
        if self.ai_engine is None:
            QMessageBox.information(self, "AI inference", "Load an ONNX model first.")
            return
        if self.source_image is None:
            QMessageBox.information(self, "AI inference", "Open an image or start the camera first.")
            return
        try:
            result = self.ai_engine.predict(self.source_image)
            annotated = annotate_detections(self.source_image, result.detections)
            self._display(annotated)
            self.statusBar().showMessage(
                f"AI: {len(result.detections)} detections | "
                f"{result.inference_ms:.1f} ms | {self.ai_model_name}"
            )
        except Exception as exc:
            log.exception("AI inference failed")
            QMessageBox.critical(self, "AI inference", str(exc))

    def closeEvent(self, event):
        self.stop_camera()
        event.accept()
