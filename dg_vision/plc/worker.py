"""Background worker for non-blocking PLC reads."""
from PySide6.QtCore import QThread, Signal

from dg_vision.plc.mc_protocol import MitsubishiMcClient, PlcConnectionSettings


class PlcReadWorker(QThread):
    completed = Signal(object)
    failed = Signal(str)

    def __init__(self, host: str, port: int, start: int, count: int, parent=None):
        super().__init__(parent)
        self.host = host
        self.port = port
        self.start_address = start
        self.count = count

    def run(self):
        try:
            settings = PlcConnectionSettings(self.host, port=self.port, timeout=2.0)
            client = MitsubishiMcClient(settings, allow_writes=False)
            values = client.read_words(self.start_address, self.count)
            self.completed.emit(values)
        except Exception as exc:
            self.failed.emit(str(exc))
