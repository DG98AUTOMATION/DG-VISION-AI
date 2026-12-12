import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path


def configure_logging(folder: str | Path = "logs") -> None:
    output = Path(folder)
    output.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    if any(getattr(handler, "_dg_vision_handler", False) for handler in root.handlers):
        return
    file_handler = RotatingFileHandler(
        output / "dg_vision.log", maxBytes=5 * 1024 * 1024,
        backupCount=5, encoding="utf-8",
    )
    stream_handler = logging.StreamHandler()
    for handler in (file_handler, stream_handler):
        handler._dg_vision_handler = True
        handler.setFormatter(logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        ))
        root.addHandler(handler)
    root.setLevel(logging.INFO)
