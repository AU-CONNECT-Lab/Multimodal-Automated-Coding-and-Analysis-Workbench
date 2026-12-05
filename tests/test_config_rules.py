from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

import pytest
import yaml

from macaw.config import hashing
from macaw.config.hashing import hash_extractor_config
from macaw.config.loader import resolve_config, scaffold_project_config
from macaw.exceptions import ConfigError


@pytest.fixture
def project(tmp_path):
    path = tmp_path / "project.yaml"
    scaffold_project_config(path, name="demo", raw_dir=tmp_path / "raw", output_dir=tmp_path / "out", roles=("parent", "child"))
    return path


def test_each_person_needs_a_role(project):
    with pytest.raises(ConfigError, match="one role per person"):
        resolve_config(project, cli_overrides=["project.n_subjects=3"])
    assert resolve_config(project, cli_overrides=["project.n_subjects=3", "project.roles=[a, b, c]"]).project.roles == ["a", "b", "c"]


def test_a_language_model_setting_leaves_rule_based_coding_alone(project):
    before = resolve_config(project)
    after = resolve_config(project, cli_overrides=["coding.llm.n_samples=3"])
    assert hash_extractor_config(before, "coding.layer_a") == hash_extractor_config(after, "coding.layer_a")
    assert hash_extractor_config(before, "coding.judge") != hash_extractor_config(after, "coding.judge")


def test_a_backchannel_word_leaves_the_language_model_alone(project):
    before = resolve_config(project)
    after = resolve_config(project, cli_overrides=["coding.backchannel_lexicon=[mm]"])
    assert hash_extractor_config(before, "coding.judge") == hash_extractor_config(after, "coding.judge")
    assert hash_extractor_config(before, "coding.layer_a") != hash_extractor_config(after, "coding.layer_a")


def test_where_the_language_model_answers_leaves_its_coding_alone(project):
    before = resolve_config(project)
    after = resolve_config(project, cli_overrides=["coding.llm.base_url=http://gpu-node:11434/v1", "coding.llm.timeout_s=900"])
    assert hash_extractor_config(before, "coding.judge") == hash_extractor_config(after, "coding.judge")


def _settled(path: Path, seconds_ago: float = 60) -> None:
    moment = int((time.time() - seconds_ago) * 1e9)
    os.utime(path, ns=(moment, moment))


def test_a_referenced_file_is_read_once_as_it_stands_and_again_once_changed(project, tmp_path, monkeypatch):
    read = []
    content_hash = hashing._content_hash
    monkeypatch.setattr(hashing, "_content_hash", lambda path: read.append(Path(path).name) or content_hash(path))
    weights, codebook = tmp_path / "weights.pt", tmp_path / "acts.yaml"
    weights.write_bytes(b"a" * 4096)
    codebook.write_text("name: acts\n", encoding="utf-8")
    _settled(weights)
    _settled(codebook)
    data = yaml.safe_load(project.read_text(encoding="utf-8"))
    data["pose"] = {"backend": "yolo", "model": "weights.pt"}
    data["coding"] = {"codebook": "acts.yaml"}
    project.write_text(yaml.safe_dump(data), encoding="utf-8")
    config = resolve_config(project)
    first = [hash_extractor_config(config, "pose.detect") for _ in range(3)]
    judged = [hash_extractor_config(config, "coding.judge") for _ in range(3)]
    assert len(set(first)) == 1 and len(set(judged)) == 1 and read.count("weights.pt") == 1 and read.count("acts.yaml") == 1
    assert hashing.hash_referenced_file(weights) == hashlib.sha256(weights.read_bytes()).hexdigest()[: hashing.HASH_LENGTH]
    # the same size, a later time: read again
    weights.write_bytes(b"b" * 4096)
    _settled(weights, 30)
    codebook.write_text("name: tics\n", encoding="utf-8")
    _settled(codebook, 30)
    assert hash_extractor_config(config, "pose.detect") != first[0] and read.count("weights.pt") == 2
    assert hash_extractor_config(config, "coding.judge") != judged[0] and read.count("acts.yaml") == 2


def test_a_file_changed_a_moment_ago_is_read_every_time(project, tmp_path, monkeypatch):
    read = []
    content_hash = hashing._content_hash
    monkeypatch.setattr(hashing, "_content_hash", lambda path: read.append(Path(path).name) or content_hash(path))
    codebook = tmp_path / "acts.yaml"
    codebook.write_text("name: acts\n", encoding="utf-8")
    for _ in range(3):
        hashing.hash_referenced_file(codebook)
    assert read.count("acts.yaml") == 3


def test_an_input_file_is_hashed_once_as_it_stands(tmp_path, monkeypatch):
    from macaw.store import cache

    video = tmp_path / "camera.mp4"
    video.write_bytes(b"x" * 10_000)
    _settled(video)
    calls = []
    edges = cache._hash_edges
    monkeypatch.setattr(cache, "_hash_edges", lambda path, size: calls.append(path) or edges(path, size))
    first = [cache.hash_file(video) for _ in range(3)]
    assert len(set(first)) == 1 and len(calls) == 1
    video.write_bytes(b"y" * 10_000)
    _settled(video, 30)
    assert cache.hash_file(video) != first[0] and len(calls) == 2


def test_how_many_requests_go_at_once_leaves_the_coding_alone(project):
    before = resolve_config(project)
    after = resolve_config(project, cli_overrides=["coding.llm.concurrency=8"])
    assert hash_extractor_config(before, "coding.judge") == hash_extractor_config(after, "coding.judge")


@pytest.mark.parametrize("setting", [
    {"frame_step_s": 0}, {"f0_min_hz": 0}, {"f0_min_hz": 600}, {"f0_range_by_role": {"child": (400, 200)}}, {"min_voiced_fraction": 2},
])
def test_prosody_settings_that_cannot_work_are_refused(setting):
    from pydantic import ValidationError

    from macaw.config.schema import ProsodySection

    with pytest.raises(ValidationError):
        ProsodySection(**setting)
