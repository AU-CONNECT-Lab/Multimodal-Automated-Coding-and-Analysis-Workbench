from __future__ import annotations

import os
import time

from macaw.config import loader


def _settle(path, seconds_ago=10.0):
    then = time.time() - seconds_ago
    os.utime(path, (then, then))


def test_a_settings_file_read_again_is_a_fresh_copy(tmp_path, monkeypatch):
    path = tmp_path / "project.yaml"
    path.write_text("project:\n  name: one\n", encoding="utf-8")
    _settle(path)
    parsed = []
    real = loader._parse_yaml
    monkeypatch.setattr(loader, "_parse_yaml", lambda p, layer: parsed.append(p) or real(p, layer))
    first, _ = loader.load_yaml(path)
    first["project"]["name"] = "changed by a caller"
    second, sources = loader.load_yaml(path)
    assert second["project"]["name"] == "one" and len(parsed) == 1
    assert sources["project.name"].line == 2


def test_a_settings_file_changed_is_read_again(tmp_path):
    path = tmp_path / "project.yaml"
    path.write_text("project:\n  name: one\n", encoding="utf-8")
    _settle(path, 20)
    assert loader.load_yaml(path)[0]["project"]["name"] == "one"
    path.write_text("project:\n  name: two, longer\n", encoding="utf-8")
    _settle(path, 10)
    assert loader.load_yaml(path)[0]["project"]["name"] == "two, longer"


def test_a_settings_file_written_a_moment_ago_is_read_every_time(tmp_path, monkeypatch):
    path = tmp_path / "project.yaml"
    path.write_text("project:\n  name: one\n", encoding="utf-8")
    parsed = []
    real = loader._parse_yaml
    monkeypatch.setattr(loader, "_parse_yaml", lambda p, layer: parsed.append(p) or real(p, layer))
    loader.load_yaml(path)
    loader.load_yaml(path)
    assert len(parsed) == 2
    # unless the block that wrote it says nothing else writes it
    with loader.read_once(path):
        loader.load_yaml(path)
        loader.load_yaml(path)
    assert len(parsed) == 3
    loader.load_yaml(path)
    assert len(parsed) == 4
