"""Unhandled exception capture."""
from __future__ import annotations

import logging
import sys
import threading
import traceback
from datetime import datetime
from pathlib import Path


def install_crash_handlers(folder: str | Path) -> None:
    target = Path(folder)
    target.mkdir(parents=True, exist_ok=True)

    def write_report(exc_type, exc_value, exc_tb, thread_name="main"):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        report = target / f"crash_{stamp}.txt"
        content = (
            f"Thread: {thread_name}\n"
            f"Exception: {exc_type.__name__}: {exc_value}\n\n"
            + "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        )
        report.write_text(content, encoding="utf-8")
        logging.getLogger(__name__).critical(
            "Unhandled exception in %s; report saved to %s", thread_name, report,
            exc_info=(exc_type, exc_value, exc_tb),
        )

    previous_sys_hook = sys.excepthook

    def main_hook(exc_type, exc_value, exc_tb):
        write_report(exc_type, exc_value, exc_tb)
        previous_sys_hook(exc_type, exc_value, exc_tb)

    sys.excepthook = main_hook

    if hasattr(threading, "excepthook"):
        def thread_hook(args):
            write_report(args.exc_type, args.exc_value, args.exc_traceback,
                         getattr(args.thread, "name", "worker"))
        threading.excepthook = thread_hook
