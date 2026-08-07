import importlib.util
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "scripts" / "graph" / "preflight_unseen_pipeline.py"
SPEC = importlib.util.spec_from_file_location("preflight_unseen_pipeline", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_manifest_path_prefers_existing_cwd_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    relative = Path("outputs") / "actions.npz"
    relative.parent.mkdir()
    relative.touch()
    manifest = tmp_path / "stage" / "manifest.json"
    assert MODULE.resolve_manifest_path(manifest, str(relative)) == (
        tmp_path / relative
    )


def test_manifest_path_resolves_absolute_path(tmp_path):
    target = tmp_path / "video.mp4"
    assert MODULE.resolve_manifest_path(
        tmp_path / "manifest.json", str(target)
    ) == target
