import json
from pathlib import Path
from dg_vision.core.models import Recipe


def save_recipe(recipe: Recipe, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(recipe.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")


def load_recipe(path: str | Path) -> Recipe:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return Recipe.from_dict(data)
