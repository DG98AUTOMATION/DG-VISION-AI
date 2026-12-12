import numpy as np

from dg_vision.camera.worker import CameraWorker


class UnavailableStream:
    def __init__(self):
        self.closed = False

    def open(self):
        return True

    def read(self):
        return False, None

    def close(self):
        self.closed = True


def test_camera_worker_stops_after_repeated_frame_failures(qapp):
    camera = UnavailableStream()
    errors = []
    worker = CameraWorker(camera, max_consecutive_failures=3, retry_delay=0.001)
    worker.camera_error.connect(errors.append)
    worker.start()
    assert worker.wait(2000)
    qapp.processEvents()
    assert camera.closed
    assert errors
    assert "stream lost" in errors[0].lower()


class ContinuousStream:
    def __init__(self):
        self.closed = False

    def open(self):
        return True

    def read(self):
        return True, np.zeros((4, 4, 3), dtype=np.uint8)

    def close(self):
        self.closed = True


def test_camera_worker_can_be_stopped_cleanly():
    camera = ContinuousStream()
    worker = CameraWorker(camera, max_consecutive_failures=100)
    worker.start()
    assert worker.stop(timeout_ms=2000)
    assert camera.closed
