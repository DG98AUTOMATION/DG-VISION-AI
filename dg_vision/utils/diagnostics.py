"""Runtime diagnostics export for support and production troubleshooting."""
from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from dg_vision import __version__


def collect_diagnostics() -> dict:
    data = {
        "application": "DG Vision Studio AI",
        "version": __version__,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "cpu_count": __import__("os").cpu_count(),
    }
    try:
        import PySide6
        data["pyside6"] = PySide6.__version__
    except Exception as exc:
        data["pyside6"] = None
        data["pyside6_error"] = str(exc)
    try:
        import onnxruntime
        data["onnxruntime"] = onnxruntime.__version__
        data["onnx_providers"] = onnxruntime.get_available_providers()
    except Exception as exc:
        data["onnxruntime"] = None
        data["onnx_providers"] = []
        data["onnxruntime_error"] = str(exc)
    try:
        import psutil
        data["memory"] = {
            "total_bytes": psutil.virtual_memory().total,
            "available_bytes": psutil.virtual_memory().available,
        }
    except Exception:
        data["memory"] = None
    return data


def export_diagnostics(path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(collect_diagnostics(), indent=2), encoding="utf-8")
    return target
