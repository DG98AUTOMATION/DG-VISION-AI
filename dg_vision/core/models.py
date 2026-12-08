from dataclasses import asdict, dataclass, field


@dataclass
class Roi:
    name: str
    x: int
    y: int
    width: int
    height: int
    enabled: bool = True


@dataclass
class Recipe:
    name: str = "Default"
    operation: str = "Original"
    camera_index: int = 0
    rois: list[Roi] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Recipe":
        rois = [Roi(**item) for item in data.get("rois", [])]
        return cls(
            name=data.get("name", "Default"),
            operation=data.get("operation", "Original"),
            camera_index=int(data.get("camera_index", 0)),
            rois=rois,
        )
