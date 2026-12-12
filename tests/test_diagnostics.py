import json

from dg_vision.utils.diagnostics import collect_diagnostics, export_diagnostics
from dg_vision.utils.paths import get_app_data_dir


def test_diagnostics_include_runtime_versions(tmp_path):
    data = collect_diagnostics()
    assert data["application"] == "DG Vision Studio AI"
    assert data["python"]
    assert data["opencv"]
    assert data["numpy"]
    path = export_diagnostics(tmp_path / "support" / "diagnostics.json")
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["version"] == data["version"]


def test_windows_app_data_uses_local_appdata(tmp_path, monkeypatch):
    import dg_vision.utils.paths as paths

    monkeypatch.setattr(paths.platform, "system", lambda: "Windows")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    result = get_app_data_dir()
    assert result == tmp_path / "DG98AUTOMATION" / "DG Vision Studio AI"
    assert result.is_dir()
