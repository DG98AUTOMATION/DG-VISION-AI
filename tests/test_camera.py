import numpy as np

from dg_vision.camera.opencv_camera import OpenCVCamera


class FakeCapture:
    def __init__(self, opened=True, frame=None):
        self.opened = opened
        self.frame = frame if frame is not None else np.zeros((24, 32, 3), dtype=np.uint8)
        self.released = False
        self.settings = {}

    def isOpened(self):
        return self.opened

    def set(self, key, value):
        self.settings[key] = value
        return True

    def read(self):
        return (True, self.frame) if self.opened else (False, None)

    def release(self):
        self.released = True


def test_camera_adapter_opens_sets_resolution_and_reads_frame(monkeypatch):
    fake = FakeCapture()
    monkeypatch.setattr(
        "dg_vision.camera.opencv_camera.cv2.VideoCapture",
        lambda *args: fake,
    )
    camera = OpenCVCamera(index=3, width=640, height=480)

    assert camera.open() is True
    ok, frame = camera.read()
    assert ok is True
    assert frame.shape == (24, 32, 3)
    assert fake.settings
    camera.close()
    assert fake.released
    assert camera.capture is None


def test_camera_adapter_returns_false_when_device_is_unavailable(monkeypatch):
    fake = FakeCapture(opened=False)
    monkeypatch.setattr(
        "dg_vision.camera.opencv_camera.cv2.VideoCapture",
        lambda *args: fake,
    )
    camera = OpenCVCamera(index=99)

    assert camera.open() is False
    assert camera.capture is None
    assert fake.released
    assert camera.read() == (False, None)


def test_camera_read_without_open_returns_false():
    camera = OpenCVCamera(index=0)
    assert camera.read() == (False, None)


def test_camera_uses_platform_default_backend_on_linux(monkeypatch):
    fake = FakeCapture()
    calls = []
    monkeypatch.setattr("dg_vision.camera.opencv_camera.platform.system", lambda: "Linux")
    monkeypatch.setattr(
        "dg_vision.camera.opencv_camera.cv2.VideoCapture",
        lambda *args: calls.append(args) or fake,
    )
    camera = OpenCVCamera(index=2)
    assert camera.open()
    assert calls == [(2,)]
    camera.close()
