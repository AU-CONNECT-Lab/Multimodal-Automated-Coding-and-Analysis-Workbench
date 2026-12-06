import importlib.metadata

from macaw.extractors.base import distribution_version
from macaw.extractors.video.pose import backends
from macaw.store import cache
from macaw.store.look import look


def test_within_one_look_an_installed_version_is_read_once(monkeypatch):
    asked = []
    monkeypatch.setattr(importlib.metadata, "version", lambda name: asked.append(name) or "1.0")
    assert distribution_version("pandas") == distribution_version("pandas") == "1.0"
    assert asked == ["pandas", "pandas"]
    with look({}):
        assert distribution_version("pandas") == distribution_version("pandas") == "1.0"
    assert asked == ["pandas"] * 3


def test_within_one_look_a_program_not_on_path_is_searched_for_once(monkeypatch):
    searched = []
    monkeypatch.setattr(backends.shutil, "which", lambda name: searched.append(name))
    with look({}):
        assert backends._found_on_path("yolo") is None and backends._found_on_path("yolo") is None
    assert backends._found_on_path("yolo") is None
    assert searched == ["yolo", "yolo"]


def test_within_one_look_a_file_is_hashed_once(tmp_path, monkeypatch):
    path = tmp_path / "a.bin"
    path.write_bytes(b"x")
    hashed, real = [], cache._hash_file
    monkeypatch.setattr(cache, "_hash_file", lambda found, size: hashed.append(found) or real(found, size))
    with look({}):
        assert cache.hash_file(path) == cache.hash_file(path)
    assert cache.hash_file(path) == real(path, cache._EDGE_BYTES)
    assert hashed == [path, path]
