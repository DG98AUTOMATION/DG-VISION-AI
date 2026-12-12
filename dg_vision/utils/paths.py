"""Writable per-user application storage paths."""
from __future__ import annotations

import os
import platform
from pathlib import Path


APP_FOLDER = "DG Vision Studio AI"


def get_app_data_dir() -> Path:
    if platform.system() == "Windows":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        path = base / "DG98AUTOMATION" / APP_FOLDER
    elif platform.system() == "Darwin":
        path = Path.home() / "Library" / "Application Support" / APP_FOLDER
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
        path = base / "dg-vision-studio-ai"
    path.mkdir(parents=True, exist_ok=True)
    return path
