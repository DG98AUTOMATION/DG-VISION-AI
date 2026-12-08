import sys
from PySide6.QtWidgets import QApplication

from dg_vision.ui.main_window import MainWindow
from dg_vision.utils.logging_config import configure_logging


def main() -> int:
    configure_logging()
    app = QApplication(sys.argv)
    app.setApplicationName("DG Vision Studio AI")
    app.setOrganizationName("DG98AUTOMATION")
    app.setStyle("Fusion")
    window = MainWindow()
    window.show()
    return app.exec()
