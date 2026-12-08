import json
import os
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from dg_vision.ui.main_window import MainWindow
from dg_vision.utils.logging_config import configure_logging


def _write_smoke_report(payload: dict) -> None:
    report_path = os.environ.get("DG_VISION_SMOKE_REPORT")
    if not report_path:
        report_path = str(Path("logs") / "smoke-test.json")
    target = Path(report_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> int:
    smoke_test = "--smoke-test" in sys.argv[1:]
    configure_logging()

    try:
        # Pass a clean argument list to Qt; the smoke-test flag belongs to this app.
        qt_args = [sys.argv[0]]
        app = QApplication(qt_args)
        app.setApplicationName("DG Vision Studio AI")
        app.setOrganizationName("DG98AUTOMATION")
        app.setStyle("Fusion")

        window = MainWindow()
        window.show()

        if smoke_test:
            result = {"status": "failed", "checks": {}, "timestamp": datetime.now(timezone.utc).isoformat()}
            def verify_window():
                visible = window.isVisible()
                has_central_widget = window.centralWidget() is not None
                result["checks"] = {
                    "window_visible": visible,
                    "central_widget_created": has_central_widget,
                    "window_title": window.windowTitle(),
                }
                result["status"] = "passed" if visible and has_central_widget else "failed"
                _write_smoke_report(result)
                app.exit(0 if result["status"] == "passed" else 2)

            QTimer.singleShot(1200, verify_window)

        exit_code = app.exec()
        if smoke_test:
            report_path = os.environ.get("DG_VISION_SMOKE_REPORT")
            if not report_path or not Path(report_path).exists():
                _write_smoke_report({
                    "status": "failed",
                    "reason": "Application exited without producing a smoke-test report.",
                    "exit_code": exit_code,
                })
                return 3
        return exit_code
    except Exception as exc:
        if smoke_test:
            _write_smoke_report({
                "status": "failed",
                "error": str(exc),
                "traceback": traceback.format_exc(),
            })
        raise


if __name__ == "__main__":
    raise SystemExit(main())
