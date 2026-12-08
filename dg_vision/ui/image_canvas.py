import cv2
import numpy as np
from PySide6.QtCore import Qt, QRectF, Signal
from PySide6.QtGui import QImage, QPainter, QPen, QBrush
from PySide6.QtWidgets import QWidget

from dg_vision.core.models import Roi


class ImageCanvas(QWidget):
    """Image display with mouse-driven ROI creation, move and resize."""

    roi_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(480, 320)
        self.setStyleSheet("background:#171b22;")
        self.setMouseTracking(True)
        self.image: np.ndarray | None = None
        self.rois: list[Roi] = []
        self.selected_roi = -1
        self._image_rect = QRectF()
        self._drag_mode = None
        self._drag_start = None
        self._original_roi = None
        self._creating_index = -1
        self._handle_radius = 9

    def set_image(self, image: np.ndarray | None) -> None:
        self.image = None if image is None else image.copy()
        self.update()

    def set_rois(self, rois) -> None:
        self.rois = list(rois)
        if self.selected_roi >= len(self.rois):
            self.selected_roi = len(self.rois) - 1
        self.update()

    def _to_image(self, point):
        if self.image is None or self._image_rect.isEmpty():
            return None
        x = (point.x() - self._image_rect.left()) * self.image.shape[1] / self._image_rect.width()
        y = (point.y() - self._image_rect.top()) * self.image.shape[0] / self._image_rect.height()
        h, w = self.image.shape[:2]
        return (max(0, min(w - 1, int(x))), max(0, min(h - 1, int(y))))

    def _roi_rect_widget(self, roi):
        if self.image is None or self._image_rect.isEmpty():
            return QRectF()
        h, w = self.image.shape[:2]
        sx = self._image_rect.width() / w
        sy = self._image_rect.height() / h
        return QRectF(
            self._image_rect.left() + roi.x * sx,
            self._image_rect.top() + roi.y * sy,
            roi.width * sx,
            roi.height * sy,
        )

    def _hit_test(self, point):
        for index in range(len(self.rois) - 1, -1, -1):
            roi = self.rois[index]
            if not roi.enabled:
                continue
            rect = self._roi_rect_widget(roi)
            bottom_right = rect.bottomRight()
            handle = QRectF(
                bottom_right.x() - self._handle_radius,
                bottom_right.y() - self._handle_radius,
                self._handle_radius * 2,
                self._handle_radius * 2,
            )
            if handle.contains(point):
                return index, "resize"
            if rect.contains(point):
                return index, "move"
        return -1, None

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton or self.image is None:
            return
        point = event.position() if hasattr(event, "position") else event.pos()
        hit, mode = self._hit_test(point)
        self._drag_start = self._to_image(point)
        if self._drag_start is None:
            return
        if hit >= 0:
            self.selected_roi = hit
            self._drag_mode = mode
            roi = self.rois[hit]
            self._original_roi = (roi.x, roi.y, roi.width, roi.height)
        else:
            x, y = self._drag_start
            roi = Roi(f"ROI {len(self.rois) + 1}", x, y, 1, 1)
            self.rois.append(roi)
            self.selected_roi = len(self.rois) - 1
            self._creating_index = self.selected_roi
            self._drag_mode = "create"
            self._original_roi = (x, y, 1, 1)
        self.update()

    def mouseMoveEvent(self, event):
        if self._drag_mode is None or self._drag_start is None or self.image is None:
            point = event.position() if hasattr(event, "position") else event.pos()
            hit, _ = self._hit_test(point)
            self.setCursor(Qt.CursorShape.SizeFDiagCursor if hit >= 0 else Qt.CursorShape.CrossCursor)
            return
        point = event.position() if hasattr(event, "position") else event.pos()
        current = self._to_image(point)
        if current is None:
            return
        x0, y0 = self._drag_start
        x1, y1 = current
        roi = self.rois[self.selected_roi]
        ox, oy, ow, oh = self._original_roi
        h, w = self.image.shape[:2]
        if self._drag_mode == "move":
            roi.x = max(0, min(w - ow, ox + x1 - x0))
            roi.y = max(0, min(h - oh, oy + y1 - y0))
        elif self._drag_mode == "resize":
            roi.width = max(8, min(w - roi.x, ow + x1 - x0))
            roi.height = max(8, min(h - roi.y, oh + y1 - y0))
        elif self._drag_mode == "create":
            roi.x = min(x0, x1)
            roi.y = min(y0, y1)
            roi.width = max(1, abs(x1 - x0))
            roi.height = max(1, abs(y1 - y0))
        self.update()

    def mouseReleaseEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton or self._drag_mode is None:
            return
        if self._drag_mode == "create":
            roi = self.rois[self.selected_roi]
            if roi.width < 8 or roi.height < 8:
                self.rois.pop(self.selected_roi)
                self.selected_roi = -1
        self._drag_mode = None
        self._drag_start = None
        self._original_roi = None
        self._creating_index = -1
        self.roi_changed.emit()
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), Qt.GlobalColor.darkGray)
        if self.image is None:
            painter.setPen(Qt.GlobalColor.white)
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                             "Open an image or start a camera")
            return
        frame = self.image
        if frame.ndim == 2:
            rgb = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
        else:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, channels = rgb.shape
        qimg = QImage(rgb.data, w, h, channels * w, QImage.Format.Format_RGB888).copy()
        target = self.rect().adjusted(8, 8, -8, -8)
        scaled = qimg.scaled(target.size(), Qt.AspectRatioMode.KeepAspectRatio,
                             Qt.TransformationMode.SmoothTransformation)
        x = target.x() + (target.width() - scaled.width()) // 2
        y = target.y() + (target.height() - scaled.height()) // 2
        self._image_rect = QRectF(x, y, scaled.width(), scaled.height())
        painter.drawImage(x, y, scaled)
        for index, roi in enumerate(self.rois):
            if not roi.enabled:
                continue
            rect = self._roi_rect_widget(roi)
            selected = index == self.selected_roi
            painter.setPen(QPen(Qt.GlobalColor.yellow if selected else Qt.GlobalColor.green, 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(rect)
            if selected:
                painter.setBrush(QBrush(Qt.GlobalColor.yellow))
                painter.drawEllipse(rect.bottomRight(), 5, 5)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawText(rect.topLeft() + __import__("PySide6").QtCore.QPointF(4, -5), roi.name)
