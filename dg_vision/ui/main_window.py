import logging
from pathlib import Path

from PySide6.QtCore import QSettings
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QFormLayout, QLabel, QMainWindow, QMessageBox,
    QPushButton, QSpinBox, QStatusBar, QToolBar, QVBoxLayout, QHBoxLayout,
    QWidget, QLineEdit,
)

from dg_vision.ai.inference import OnnxDetectionEngine, annotate_detections
from dg_vision.ai.model_registry import ModelRegistry
from dg_vision.plc.worker import PlcReadWorker
from dg_vision.utils.diagnostics import export_diagnostics
from dg_vision.vision.inspection import analyze_roi
from dg_vision.utils.paths import get_app_data_dir
from dg_vision.camera.opencv_camera import OpenCVCamera
from dg_vision.camera.worker import CameraWorker
from dg_vision.core.models import Recipe, Roi
from dg_vision.core.processor import SUPPORTED_OPERATIONS, process_image
from dg_vision.core.recipe_store import load_recipe, save_recipe
from dg_vision.storage.image_store import load_image, save_image, write_image
from dg_vision.ui.image_canvas import ImageCanvas

log = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    def __init__(self, app_data_dir: str | Path | None = None):
        super().__init__()
        self.setWindowTitle("DG Vision Studio AI")
        self.resize(1280, 800)
        self.current_image = None
        self.source_image = None
        self.rois: list[Roi] = []
        self.worker: CameraWorker | None = None
        self.app_data_dir = Path(app_data_dir) if app_data_dir else get_app_data_dir()
        self.app_data_dir.mkdir(parents=True, exist_ok=True)
        self.settings = QSettings("DG98AUTOMATION", "DG Vision Studio AI")
        self.model_registry = ModelRegistry(self.app_data_dir / "models")
        self.plc_worker: PlcReadWorker | None = None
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
            ("Analyze ROIs", self.analyze_rois),
            ("Export Diagnostics", self.export_diagnostics_dialog),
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
        self.camera_index.setValue(int(self.settings.value("camera_index", 0)))
        form.addRow("Device index", self.camera_index)
        panel.addLayout(form)

        panel.addWidget(QLabel("<b>MITSUBISHI PLC (READ ONLY)</b>"))
        self.plc_host = QLineEdit()
        self.plc_host.setPlaceholderText("PLC IP address")
        self.plc_port = QSpinBox()
        self.plc_port.setRange(1, 65535)
        self.plc_port.setValue(5000)
        self.plc_address = QSpinBox()
        self.plc_address.setRange(0, 0xFFFFFF)
        self.plc_address.setValue(0)
        self.plc_count = QSpinBox()
        self.plc_count.setRange(1, 120)
        self.plc_count.setValue(1)
        plc_form = QFormLayout()
        plc_form.addRow("IP address", self.plc_host)
        plc_form.addRow("TCP port", self.plc_port)
        plc_form.addRow("Start D", self.plc_address)
        plc_form.addRow("Word count", self.plc_count)
        panel.addLayout(plc_form)
        self.plc_read_button = QPushButton("Read PLC D registers")
        self.plc_read_button.clicked.connect(self.read_plc_words)
        panel.addWidget(self.plc_read_button)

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
            path = save_image(self.source_image, self.app_data_dir / "captures")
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

    def read_plc_words(self):
        host = self.plc_host.text().strip()
        if not host:
            QMessageBox.information(self, "PLC", "Enter the PLC IP address first.")
            return
        if self.plc_worker is not None and self.plc_worker.isRunning():
            return
        self.plc_read_button.setEnabled(False)
        self.plc_worker = PlcReadWorker(
            host, self.plc_port.value(), self.plc_address.value(), self.plc_count.value(), self
        )
        self.plc_worker.completed.connect(self.on_plc_read_completed)
        self.plc_worker.failed.connect(self.on_plc_read_failed)
        self.plc_worker.finished.connect(lambda: self.plc_read_button.setEnabled(True))
        self.plc_worker.start()
        self.statusBar().showMessage("Reading PLC D registers...")

    def on_plc_read_completed(self, values):
        address = self.plc_address.value()
        message = f"D{address}: " + ", ".join(str(value) for value in values)
        self.statusBar().showMessage(message)
        log.info("PLC read completed: %s", message)

    def on_plc_read_failed(self, message):
        self.statusBar().showMessage("PLC read failed")
        log.warning("PLC read failed: %s", message)
        QMessageBox.warning(self, "PLC read", message)

    def analyze_rois(self):
        if self.source_image is None:
            QMessageBox.information(self, "ROI analysis", "Open an image or start the camera first.")
            return
        if not self.rois:
            QMessageBox.information(self, "ROI analysis", "Draw at least one ROI first.")
            return
        lines = []
        try:
            for roi in self.rois:
                if not roi.enabled:
                    continue
                metrics = analyze_roi(
                    self.source_image, roi.x, roi.y, roi.width, roi.height
                )
                lines.append(
                    f"{roi.name}: {metrics.width_px}x{metrics.height_px}px | "
                    f"Area {metrics.area_px}px | Mean {metrics.mean_intensity:.1f} | "
                    f"Edges {metrics.edge_density:.1%}"
                )
            report = "\n".join(lines) if lines else "No enabled ROI."
            self.statusBar().showMessage("ROI analysis completed")
            QMessageBox.information(self, "ROI analysis", report)
        except Exception as exc:
            log.exception("ROI analysis failed")
            QMessageBox.warning(self, "ROI analysis", str(exc))

    def export_diagnostics_dialog(self):
        default_path = self.app_data_dir / "diagnostics.json"
        path, _ = QFileDialog.getSaveFileName(
            self, "Export diagnostics", str(default_path), "JSON (*.json)"
        )
        if not path:
            return
        try:
            export_diagnostics(path)
            self.statusBar().showMessage(f"Diagnostics exported: {path}")
        except Exception as exc:
            log.exception("Diagnostics export failed")
            QMessageBox.warning(self, "Diagnostics", str(exc))

    def closeEvent(self, event):
        self.settings.setValue("camera_index", self.camera_index.value())
        self.stop_camera()
        if self.plc_worker is not None and self.plc_worker.isRunning():
            self.plc_worker.wait(3000)
        event.accept()
