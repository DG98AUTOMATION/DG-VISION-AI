import numpy as np
import pytest

from dg_vision.camera.harvesters_camera import HarvestersCamera


class FakeComponent:
    def __init__(self, data, width, height, data_format):
        self.data = data
        self.width = width
        self.height = height
        self.data_format = data_format


class FakeBuffer:
    def __init__(self, component):
        self.payload = type("Payload", (), {"components": [component]})()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class FakeAcquirer:
    def __init__(self, component):
        self.component = component
        self.started = False
        self.stopped = False
        self.destroyed = False

    def start(self):
        self.started = True

    def fetch(self, timeout=1):
        return FakeBuffer(self.component)

    def stop(self):
        self.stopped = True

    def destroy(self):
        self.destroyed = True


class FakeHarvester:
    def __init__(self, component):
        self.component = component
        self.device_info_list = [object()]
        self.acquirer = FakeAcquirer(component)
        self.reset_called = False

    def add_file(self, path):
        self.cti_path = path

    def update(self):
        pass

    def create(self, index):
        assert index == 0
        return self.acquirer

    def reset(self):
        self.reset_called = True


def test_harvesters_camera_reads_mono8(tmp_path):
    cti = tmp_path / "producer.cti"
    cti.write_bytes(b"fake")
    component = FakeComponent(np.arange(12, dtype=np.uint8), 4, 3, "Mono8")
    holder = {}
    def factory():
        holder["harvester"] = FakeHarvester(component)
        return holder["harvester"]

    camera = HarvestersCamera(cti, harvester_factory=factory)
    assert camera.open()
    ok, frame = camera.read()
    assert ok and frame.shape == (3, 4)
    camera.close()
    assert holder["harvester"].acquirer.destroyed
    assert holder["harvester"].reset_called


def test_harvesters_camera_converts_rgb8_to_bgr(tmp_path):
    cti = tmp_path / "producer.cti"
    cti.write_bytes(b"fake")
    rgb = np.array([255, 0, 0], dtype=np.uint8)
    component = FakeComponent(np.tile(rgb, 4), 2, 2, "RGB8")
    camera = HarvestersCamera(cti, harvester_factory=lambda: FakeHarvester(component))
    assert camera.open()
    ok, frame = camera.read()
    assert ok and frame.shape == (2, 2, 3)
    assert tuple(frame[0, 0]) == (0, 0, 255)
    camera.close()


def test_harvesters_camera_rejects_missing_producer(tmp_path):
    camera = HarvestersCamera(tmp_path / "missing.cti", harvester_factory=lambda: None)
    with pytest.raises(FileNotFoundError):
        camera.open()
