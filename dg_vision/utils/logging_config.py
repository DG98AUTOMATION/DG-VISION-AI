import logging
from pathlib import Path


def configure_logging() -> None:
    folder = Path("logs")
    folder.mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(folder / "dg_vision.log", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
