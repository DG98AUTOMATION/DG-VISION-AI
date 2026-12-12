import json
import os
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from dg_vision.ui.main_window import MainWindow
from dg_vision.utils.crash_report import install_crash_handlers
from dg_vision.utils.logging_config import configure_logging
from dg_vision.utils.paths import get_app_data_dir


def _write_smoke_report(payload: dict) -> None:
    report_path = os.environ.get("DG_VISION_SMOKE_REPORT")
    if not report_path:
        report_path = str(get_app_data_dir() / "logs" / "smoke-test.json")
    target = Path(report_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> int:
    smoke_test = "--smoke-test" in sys.argv[1:]
    app_data = get_app_data_dir()
    configure_logging(app_data / "logs")
    install_crash_handlers(app_data / "crashes")

    try:
        qt_args = [sys.argv[0]]
        app = QApplication(qt_args)
        app.setApplicationName("DG Vision Studio AI")
        app.setOrganizationName("DG98AUTOMATION")
        app.setStyle("Fusion")

        window = MainWindow(app_data_dir=app_data)
        window.show()

        if smoke_test:
            result = {
                "status": "failed",
                "checks": {},
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }

            def verify_window():
                visible = window.isVisible()
                has_central_widget = window.centralWidget() is not None
                result["checks"] = {
                    "window_visible": visible,
                    "central_widget_created": has_central_widget,
                    "window_title": window.windowTitle(),
                    "app_data_writable": app_data.exists() and os.access(app_data, os.W_OK),
                    "model_registry_created": (app_data / "models").exists(),
                }
                result["status"] = "passed" if all(
                    result["checks"][key] for key in (
                        "window_visible", "central_widget_created",
                        "app_data_writable", "model_registry_created",
                    )
                ) else "failed"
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
