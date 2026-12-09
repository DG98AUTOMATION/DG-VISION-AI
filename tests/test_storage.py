import cv2
import numpy as np

from dg_vision.core.models import Recipe, Roi
from dg_vision.core.recipe_store import load_recipe, save_recipe
from dg_vision.storage.image_store import save_image


def test_recipe_round_trip(tmp_path):
    recipe = Recipe(
        name="Connector inspection",
        operation="Canny",
        camera_index=2,
        rois=[Roi("Pin area", 12, 18, 80, 40)],
    )
    path = tmp_path / "recipes" / "connector.json"
    save_recipe(recipe, path)
    loaded = load_recipe(path)
    assert loaded.name == recipe.name
    assert loaded.operation == recipe.operation
    assert loaded.camera_index == 2
    assert loaded.rois[0] == recipe.rois[0]


def test_capture_image_is_written_and_readable(tmp_path):
    image = np.full((32, 48, 3), 127, dtype=np.uint8)
    path = save_image(image, tmp_path / "captures")
    assert path.exists()
    loaded = cv2.imread(str(path))
    assert loaded is not None
    assert loaded.shape == image.shape
