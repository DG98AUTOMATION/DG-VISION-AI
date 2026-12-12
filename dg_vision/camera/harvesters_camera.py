"""Optional GenICam USB3 Vision/GigE Vision adapter via Harvesters.

Requires the camera manufacturer's GenTL Producer (.cti) file and
requirements-industrial-camera.txt. Supports Mono8, RGB8 and BGR8 payloads.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from dg_vision.camera.base import CameraBase


class HarvestersCamera(CameraBase):
    def __init__(self, cti_path: str | Path, index: int = 0,
                 timeout: float = 1.0, harvester_factory: Callable | None = None):
        self.cti_path = Path(cti_path)
        self.index = int(index)
        self.timeout = float(timeout)
        self.harvester_factory = harvester_factory
        self.harvester = None
        self.acquirer = None

    def open(self) -> bool:
        if not self.cti_path.is_file():
            raise FileNotFoundError(f"GenTL Producer file not found: {self.cti_path}")
        if self.harvester_factory is None:
            try:
                from harvesters.core import Harvester
            except ImportError as exc:
                raise RuntimeError(
                    "Harvesters is not installed. Install requirements-industrial-camera.txt."
                ) from exc
            factory = Harvester
        else:
            factory = self.harvester_factory
        self.harvester = factory()
        self.harvester.add_file(str(self.cti_path))
        self.harvester.update()
        if self.index < 0 or self.index >= len(self.harvester.device_info_list):
            self.close()
            return False
        self.acquirer = self.harvester.create(self.index)
        self.acquirer.start()
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.acquirer is None:
            return False, None
        with self.acquirer.fetch(timeout=self.timeout) as buffer:
            if not buffer.payload.components:
                return False, None
            component = buffer.payload.components[0]
            height = int(component.height)
            width = int(component.width)
            pixel_format = str(component.data_format).upper()
            data = np.asarray(component.data)
            if "MONO8" in pixel_format:
                frame = data.reshape(height, width)
            elif "RGB8" in pixel_format or "BGR8" in pixel_format:
                frame = data.reshape(height, width, 3)
                if "RGB8" in pixel_format:
                    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            else:
                raise ValueError(f"Unsupported GenICam pixel format: {component.data_format}")
            return True, np.ascontiguousarray(frame)

    def close(self) -> None:
        if self.acquirer is not None:
            try:
                self.acquirer.stop()
            finally:
                self.acquirer.destroy()
                self.acquirer = None
        if self.harvester is not None:
            try:
                self.harvester.reset()
            finally:
                self.harvester = None
