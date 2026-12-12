from pathlib import Path

import pytest

from dg_vision.ai.model_registry import ModelRegistry


def test_register_model_and_labels(tmp_path):
    source = tmp_path / "demo.onnx"
    source.write_bytes(b"fake-model")
    labels = tmp_path / "labels.txt"
    labels.write_text("good\ndefect", encoding="utf-8")
    registry = ModelRegistry(tmp_path / "models")

    info = registry.register(source, "Connector QC", labels, 0.4, 0.5)

    assert info.name == "Connector QC"
    assert registry.resolve(info).read_bytes() == b"fake-model"
    assert (tmp_path / "models" / "Connector QC.labels.txt").read_text(encoding="utf-8") == "good\ndefect"
    assert registry.list_models() == [info]


def test_registry_rejects_non_onnx(tmp_path):
    source = tmp_path / "model.pt"
    source.write_bytes(b"not-onnx")
    with pytest.raises(ValueError):
        ModelRegistry(tmp_path / "models").register(source)


def test_registry_rejects_invalid_thresholds(tmp_path):
    source = tmp_path / "model.onnx"
    source.write_bytes(b"fake")
    with pytest.raises(ValueError):
        ModelRegistry(tmp_path / "models").register(source, confidence=1.0)
