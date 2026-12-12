import json
import logging
from pathlib import Path

from PySide6.QtCore import QSettings
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QFormLayout, QLabel, QMainWindow, QMessageBox,
    QPushButton, QSpinBox, QStatusBar, QToolBar, QVBoxLayout, QHBoxLayout,
    QWidget, QLineEdit, QInputDialog,
)

from dg_vision.ai.inference import OnnxDetectionEngine, annotate_detections
from dg_vision.ai.worker import AIInferenceWorker
from dg_vision.ai.model_registry import ModelRegistry
from dg_vision.plc.worker import PlcReadWorker
from dg_vision.training.dataset import DatasetManager
from dg_vision.training.worker import TrainingWorker
from dg_vision.utils.diagnostics import export_diagnostics
from dg_vision.vision.inspection import analyze_roi
from dg_vision.utils.paths import get_app_data_dir
from dg_vision.camera.harvesters_camera import HarvestersCamera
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
        self.ai_worker: AIInferenceWorker | None = None
        self.ai_input_image = None
        self.training_worker: TrainingWorker | None = None
        self._build_ui()

    def _build_ui(self):
        toolbar = QToolBar("Main")
        self.addToolBar(toolbar)
        actions = [
            ("Open Image", self.open_image),
            ("Save Result", self.save_result),
            ("Start Camera", self.start_camera),
            ("Start GenICam", self.start_genicam_camera),
            ("Stop Camera", self.stop_camera),
            ("Capture", self.capture_frame),
            ("Save Recipe", self.save_recipe_dialog),
            ("Load Recipe", self.load_recipe_dialog),
            ("Load AI Model", self.load_ai_model),
            ("Run AI", self.run_ai_inference),
            ("Import Dataset Sample", self.import_dataset_sample),
            ("Prepare Dataset", self.prepare_dataset),
            ("Train YOLO", self.start_training),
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
        self.camera_width = QSpinBox()
        self.camera_width.setRange(160, 7680)
        self.camera_width.setValue(int(self.settings.value("camera_width", 1280)))
        self.camera_height = QSpinBox()
        self.camera_height.setRange(120, 4320)
        self.camera_height.setValue(int(self.settings.value("camera_height", 720)))
        form.addRow("Device index", self.camera_index)
        form.addRow("Width", self.camera_width)
        form.addRow("Height", self.camera_height)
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
        self.plc_result_label = QLabel("PLC: not connected")
        self.plc_result_label.setWordWrap(True)
        panel.addWidget(self.plc_result_label)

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
        camera = OpenCVCamera(
            index=self.camera_index.value(),
            width=self.camera_width.value(),
            height=self.camera_height.value(),
        )
        self.worker = CameraWorker(camera, self)
        self.worker.frame_ready.connect(self.on_camera_frame)
        self.worker.camera_error.connect(self.on_camera_error)
        self.worker.start()
        self.statusBar().showMessage("Starting camera...")

    def start_genicam_camera(self):
        if self.worker is not None and self.worker.isRunning():
            return
        cti_path, _ = QFileDialog.getOpenFileName(
            self, "Select camera GenTL Producer", "", "GenTL Producer (*.cti)"
        )
        if not cti_path:
            return
        camera = HarvestersCamera(cti_path, index=self.camera_index.value())
        self.worker = CameraWorker(camera, self)
        self.worker.frame_ready.connect(self.on_camera_frame)
        self.worker.camera_error.connect(self.on_camera_error)
        self.worker.start()
        self.statusBar().showMessage("Starting GenICam camera...")

    def on_camera_frame(self, frame):
        self.source_image = frame.copy()
        self._display(process_image(frame, self.operation.currentText()))

    def on_camera_error(self, message):
        self.statusBar().showMessage("Camera error")
        QMessageBox.warning(self, "Camera", message)

    def stop_camera(self):
        if self.worker is not None:
            worker = self.worker
            stopped = worker.stop()
            if stopped:
                self.worker = None
            else:
                self.statusBar().showMessage("Camera is still stopping; wait for the driver to release the frame read.")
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
        if self.ai_worker is not None and self.ai_worker.isRunning():
            return
        self.ai_input_image = self.source_image.copy()
        self.ai_worker = AIInferenceWorker(self.ai_engine, self.ai_input_image, self)
        self.ai_worker.completed.connect(self.on_ai_inference_completed)
        self.ai_worker.failed.connect(self.on_ai_inference_failed)
        self.ai_worker.start()
        self.statusBar().showMessage("AI inference running...")

    def on_ai_inference_completed(self, result):
        annotated = annotate_detections(self.ai_input_image, result.detections)
        self._display(annotated)
        self.statusBar().showMessage(
            f"AI: {len(result.detections)} detections | "
            f"{result.inference_ms:.1f} ms | {self.ai_model_name}"
        )

    def on_ai_inference_failed(self, message):
        self.statusBar().showMessage("AI inference failed")
        log.error("AI inference failed: %s", message)
        QMessageBox.critical(self, "AI inference", message)

    def _get_dataset_manager(self):
        dataset_dir = self.app_data_dir / "datasets" / "default"
        class_file = dataset_dir / "classes.json"
        if class_file.is_file():
            try:
                classes = json.loads(class_file.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "Dataset", f"Cannot read classes.json: {exc}")
                return None
        else:
            text, accepted = QInputDialog.getText(
                self, "Dataset classes", "Enter class names separated by commas:",
                text="defect, good",
            )
            if not accepted:
                return None
            classes = [name.strip() for name in text.split(",") if name.strip()]
            if not classes:
                QMessageBox.warning(self, "Dataset", "Enter at least one class name.")
                return None
            dataset_dir.mkdir(parents=True, exist_ok=True)
            class_file.write_text(
                json.dumps(classes, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        try:
            return DatasetManager(dataset_dir, classes)
        except Exception as exc:
            QMessageBox.warning(self, "Dataset", str(exc))
            return None

    def import_dataset_sample(self):
        image_path, _ = QFileDialog.getOpenFileName(
            self, "Select training image", "",
            "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)",
        )
        if not image_path:
            return
        label_path, _ = QFileDialog.getOpenFileName(
            self, "Select YOLO label", str(Path(image_path).parent), "YOLO label (*.txt)"
        )
        if not label_path:
            return
        manager = self._get_dataset_manager()
        if manager is None:
            return
        try:
            sample = manager.add_sample(image_path, label_path)
            self.statusBar().showMessage(f"Dataset sample imported: {sample.sample_id}")
        except Exception as exc:
            log.exception("Dataset import failed")
            QMessageBox.warning(self, "Dataset import", str(exc))

    def prepare_dataset(self):
        manager = self._get_dataset_manager()
        if manager is None:
            return
        try:
            split = manager.create_split(validation_ratio=0.2, seed=42)
            yaml_path = manager.export_yaml()
            QMessageBox.information(
                self, "Dataset ready",
                f"Training images: {split['train']}\n"
                f"Validation images: {split['val']}\n\n"
                f"Dataset config: {yaml_path}",
            )
            self.statusBar().showMessage("YOLO dataset prepared")
        except Exception as exc:
            QMessageBox.warning(self, "Dataset", str(exc))

    def start_training(self):
        if self.training_worker is not None and self.training_worker.isRunning():
            return
        dataset_yaml = self.app_data_dir / "datasets" / "default" / "data.yaml"
        if not dataset_yaml.is_file():
            QMessageBox.information(self, "Training", "Prepare a dataset before training.")
            return
        model_path, _ = QFileDialog.getOpenFileName(
            self, "Select local YOLO weights", "", "YOLO weights (*.pt *.yaml)"
        )
        if not model_path:
            return
        self.training_worker = TrainingWorker(model_path, dataset_yaml, self)
        self.training_worker.completed.connect(self.on_training_completed)
        self.training_worker.failed.connect(self.on_training_failed)
        self.training_worker.start()
        self.statusBar().showMessage("YOLO training started (CPU, 50 epochs)...")

    def on_training_completed(self, result):
        self.statusBar().showMessage("YOLO training completed")
        QMessageBox.information(
            self, "Training completed",
            "Training finished. Check the dataset runs folder for weights and metrics.",
        )

    def on_training_failed(self, message):
        self.statusBar().showMessage("YOLO training failed")
        log.error("YOLO training failed: %s", message)
        QMessageBox.warning(self, "Training", message)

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
        self.plc_result_label.setText(message)
        log.info("PLC read completed: %s", message)

    def on_plc_read_failed(self, message):
        self.statusBar().showMessage("PLC read failed")
        self.plc_result_label.setText(f"PLC error: {message}")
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
        if self.training_worker is not None and self.training_worker.isRunning():
            QMessageBox.warning(self, "Training", "Wait for the training job to finish before closing the application.")
            event.ignore()
            return
        self.settings.setValue("camera_index", self.camera_index.value())
        self.settings.setValue("camera_width", self.camera_width.value())
        self.settings.setValue("camera_height", self.camera_height.value())
        self.stop_camera()
        if self.worker is not None and self.worker.isRunning():
            QMessageBox.warning(self, "Camera", "The camera driver is still responding. Wait for it to stop before closing.")
            event.ignore()
            return
        if self.plc_worker is not None and self.plc_worker.isRunning():
            if not self.plc_worker.wait(3000):
                QMessageBox.warning(self, "PLC", "Wait for the PLC request to finish before closing.")
                event.ignore()
                return
        if self.ai_worker is not None and self.ai_worker.isRunning():
            if not self.ai_worker.wait(5000):
                QMessageBox.warning(self, "AI", "Wait for inference to finish before closing.")
                event.ignore()
                return
        event.accept()
