from PIL import Image
import pytest

from dg_vision.training.dataset import DatasetManager


def make_sample(folder, name, label_text="0 0.5 0.5 0.2 0.2"):
    image = folder / f"{name}.png"
    Image.new("RGB", (80, 60), "white").save(image)
    label = folder / f"{name}.txt"
    label.write_text(label_text, encoding="utf-8")
    return image, label


def test_dataset_import_split_and_yaml(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    manager = DatasetManager(tmp_path / "dataset", ["defect", "good"])
    for name in ("part_a", "part_b", "part_c", "part_d", "part_e"):
        manager.add_sample(*make_sample(source, name))
    split = manager.create_split(validation_ratio=0.2, seed=7)
    assert split == {"train": 4, "val": 1}
    assert len(list((tmp_path / "dataset/images/train").glob("*.png"))) == 4
    assert len(list((tmp_path / "dataset/images/val").glob("*.png"))) == 1
    yaml_path = manager.export_yaml()
    text = yaml_path.read_text(encoding="utf-8")
    assert "images/train" in text and "images/val" in text
    assert "defect" in text and "good" in text


def test_rejects_invalid_yolo_label(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    image, label = make_sample(source, "bad", "0 1.5 0.5 0.2 0.2")
    manager = DatasetManager(tmp_path / "dataset", ["defect"])
    with pytest.raises(ValueError):
        manager.add_sample(image, label)


def test_split_requires_two_samples(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    manager = DatasetManager(tmp_path / "dataset", ["defect"])
    manager.add_sample(*make_sample(source, "only"))
    with pytest.raises(ValueError):
        manager.create_split()


def test_duplicate_sample_names_are_unique(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    manager = DatasetManager(tmp_path / "dataset", ["defect"])
    first = make_sample(source, "same")
    manager.add_sample(*first)
    second = make_sample(source, "same")
    sample = manager.add_sample(*second)
    assert sample.sample_id == "same_0001"


def test_same_stem_different_extension_gets_unique_id(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    manager = DatasetManager(tmp_path / "dataset", ["defect"])
    first_image, first_label = make_sample(source, "same")
    manager.add_sample(first_image, first_label)
    second_image = source / "same.jpg"
    Image.new("RGB", (80, 60), "white").save(second_image)
    sample = manager.add_sample(second_image, first_label)
    assert sample.sample_id == "same_0001"


def test_rejects_label_with_mismatched_stem(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    image, _ = make_sample(source, "image")
    other_label = source / "other.txt"
    other_label.write_text("0 0.5 0.5 0.2 0.2", encoding="utf-8")
    manager = DatasetManager(tmp_path / "dataset", ["defect"])
    with pytest.raises(ValueError, match="filename must match"):
        manager.add_sample(image, other_label)
