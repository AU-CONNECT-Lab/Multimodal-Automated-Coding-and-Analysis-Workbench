"""A cache hit has to look exactly like a real run to everything downstream. That invariant is
what these cover; it is also what the annotations bug in _stage_payload broke."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pandas as pd
import pytest

from macaw.exceptions import CacheCorruptError, InputNotFoundError
from macaw.execution import runner
from macaw.execution.runner import _stage_payload
from macaw.project.layout import make_layout
from macaw.store import cache as cache_store
from macaw.store.keypoints import read_keypoints, write_keypoints, write_no_keypoints
from macaw.store.longtable import build_long_rows, read_long_table
from macaw.store.schema import KEYPOINT_SCHEMA, Scale, coerce_frame, empty_frame

EXTRACTOR = "coding.layer_a"
RECORDING = "sub-003_ses-12mo"


def _write(path, text="x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def produced(tmp_path):
    """Everything one extractor leaves behind after a real run."""
    layout = make_layout(tmp_path / "derivatives")
    _write(layout.long_table_path(RECORDING) / f"{EXTRACTOR}.parquet", "rows")
    _write(layout.step_annotations_path(RECORDING, EXTRACTOR), "annotations")
    _write(layout.manifest_fragment_path(RECORDING, EXTRACTOR), "{}")
    _write(layout.warnings_path(RECORDING, EXTRACTOR), "[]")
    _write(layout.artifacts_dir(RECORDING, EXTRACTOR) / "parent.wav", "audio")
    return layout


@pytest.fixture
def payload(produced, tmp_path):
    target = tmp_path / "workspace" / "_payload"
    _stage_payload(produced, RECORDING, EXTRACTOR, target)
    return target


def _tree(root):
    return sorted(str(path.relative_to(root)).replace("\\", "/") for path in root.rglob("*") if path.is_file())


class TestStaging:
    def test_the_long_table_is_staged(self, payload):
        assert f"features/{EXTRACTOR}.parquet" in _tree(payload)

    def test_annotations_are_staged(self, payload):
        """Leaving them out made a second run lose the table."""
        assert f"annotations/{EXTRACTOR}.parquet" in _tree(payload)

    def test_another_steps_annotations_are_left_alone(self, produced, tmp_path):
        _write(produced.step_annotations_path(RECORDING, "pose.moving"), "not mine")
        target = tmp_path / "p2"
        _stage_payload(produced, RECORDING, EXTRACTOR, target)
        assert "annotations/pose.moving.parquet" not in _tree(target)

    def test_artifacts_keep_their_extractor_directory(self, payload):
        """Without this level a restored hit lands one directory too high and the next
        extractor cannot find the tracks."""
        assert f"artifacts/{EXTRACTOR}/parent.wav" in _tree(payload)

    def test_the_manifest_fragment_and_warnings_are_staged(self, payload):
        tree = _tree(payload)
        assert f"manifest/{EXTRACTOR}.json" in tree
        assert f"warnings/{EXTRACTOR}.json" in tree

    def test_another_extractors_output_is_left_alone(self, produced, tmp_path):
        """One writer per file: a rerun of one extractor must not carry off its neighbour's."""
        _write(produced.long_table_path(RECORDING) / "prosody.frame.parquet", "not mine")
        target = tmp_path / "p3"
        _stage_payload(produced, RECORDING, EXTRACTOR, target)
        assert "features/prosody.frame.parquet" not in _tree(target)

    def test_an_extractor_with_no_annotations_stages_the_rest(self, produced, tmp_path):
        produced.step_annotations_path(RECORDING, EXTRACTOR).unlink()
        target = tmp_path / "p4"
        _stage_payload(produced, RECORDING, EXTRACTOR, target)
        tree = _tree(target)
        assert f"features/{EXTRACTOR}.parquet" in tree
        assert not any(item.startswith("annotations/") for item in tree)


class TestProvenanceStamping:
    """The runner stamps execution id and config hash on every table, the annotations table included."""

    @pytest.fixture
    def written(self, tmp_path, monkeypatch):
        layout = make_layout(tmp_path / "derivatives")
        captured = {}

        def _capture(name):
            def record(frame, path):
                captured[name] = frame
            return record

        monkeypatch.setattr(runner.longtable_store, "write_long_table", _capture("rows"))
        monkeypatch.setattr(runner.annotations_store, "write_annotations", _capture("annotations"))
        monkeypatch.setattr(runner, "write_manifest", lambda *a, **k: None)

        blank = [pd.NA, pd.NA]
        result = SimpleNamespace(
            rows=pd.DataFrame({"feature": ["a", "b"], "execution_id": blank, "config_hash": blank}),
            annotations=pd.DataFrame({"layer": ["A", "A"], "execution_id": blank, "config_hash": blank}),
            keypoints=None,
            body_model=None,
            segment_rows=None,
            specs=[],
            warnings=[],
            artifacts={},
        )
        runner._write_result(layout, RECORDING, EXTRACTOR, result, "exec-1", "cfg-1")
        return captured, result

    @pytest.mark.parametrize("table", ("rows", "annotations"))
    @pytest.mark.parametrize("column", ("execution_id", "config_hash"))
    def test_every_table_is_stamped(self, written, table, column):
        captured, _ = written
        assert captured[table][column].notna().all()

    def test_the_extractors_own_frame_is_not_mutated(self, written):
        """A cached replay stages what the extractor produced; stamping in place would make
        the payload and the written table disagree."""
        _, result = written
        assert result.annotations["execution_id"].isna().all()

    def test_a_value_the_extractor_set_is_kept(self, tmp_path, monkeypatch):
        captured = {}
        monkeypatch.setattr(
            runner.annotations_store, "write_annotations", lambda frame, path: captured.update(f=frame)
        )
        monkeypatch.setattr(runner, "write_manifest", lambda *a, **k: None)
        result = SimpleNamespace(
            rows=None,
            annotations=pd.DataFrame(
                {"layer": ["A"], "execution_id": ["from-extractor"], "config_hash": [pd.NA]}
            ),
            keypoints=None,
            body_model=None,
            segment_rows=None,
            specs=[],
            warnings=[],
            artifacts={},
        )
        runner._write_result(
            make_layout(tmp_path / "d"), RECORDING, EXTRACTOR, result, "exec-1", "cfg-1"
        )
        assert captured["f"]["execution_id"].tolist() == ["from-extractor"]
        assert captured["f"]["config_hash"].tolist() == ["cfg-1"]


class TestNobodyFound:
    """A pose run that found nobody still has to leave its file, or the next extractor cannot
    even build its cache key."""

    def _write(self, tmp_path, monkeypatch, keypoints):
        monkeypatch.setattr(runner, "write_manifest", lambda *a, **k: None)
        layout = make_layout(tmp_path / "derivatives")
        result = SimpleNamespace(
            rows=None, annotations=None, keypoints=keypoints, body_model=None, segment_rows=None, specs=[], warnings=[], artifacts={}
        )
        runner._write_result(layout, RECORDING, "pose.keypoints", result, "exec-1", "cfg-1")
        return layout.keypoints_path(RECORDING) / "pose.keypoints.parquet"

    def test_an_empty_table_is_written_and_reads_back_empty(self, tmp_path, monkeypatch):
        path = self._write(tmp_path, monkeypatch, empty_frame(KEYPOINT_SCHEMA))
        assert cache_store.hash_inputs([path])
        assert read_keypoints(path, recording_id=RECORDING).empty

    def test_an_extractor_with_no_keypoints_to_give_writes_no_file(self, tmp_path, monkeypatch):
        assert not self._write(tmp_path, monkeypatch, None).exists()

    def test_the_empty_file_sits_beside_another_sources_rows(self, tmp_path):
        """Read as a directory, the empty file must not break the schema of the whole."""
        directory = tmp_path / "keypoints"
        rows = coerce_frame(
            pd.DataFrame(
                [{"recording_id": RECORDING, "subject_id": "parent", "source": "other.pose", "video": "room.mp4", "frame": 0, "t": 0.0,
                  "joint": "nose", "x": 1.0, "y": 2.0, "z": float("nan"), "confidence": 0.9, "track_id": 0,
                  "units": "pixel", "metric_scale_valid": None}]
            ),
            KEYPOINT_SCHEMA,
            "keypoints",
        )
        write_keypoints(rows, directory)
        write_no_keypoints(directory, "pose.keypoints")
        assert len(read_keypoints(directory, recording_id=RECORDING)) == 1


class TestReplay:
    @pytest.fixture
    def key(self):
        return cache_store.CacheKey(
            extractor=EXTRACTOR, extractor_version="0.1.0", input_hash="aaa", config_hash="bbb"
        )

    def test_a_hit_reproduces_the_whole_tree(self, payload, key, tmp_path):
        entry = cache_store.store(tmp_path / "cache", key, payload)
        restored = tmp_path / "replayed"
        cache_store.restore(entry, restored)
        assert _tree(restored) == _tree(payload)

    def test_the_replayed_artifacts_sit_where_the_next_extractor_looks(self, payload, key, tmp_path):
        entry = cache_store.store(tmp_path / "cache", key, payload)
        restored = tmp_path / "replayed"
        cache_store.restore(entry, restored)
        assert (restored / "artifacts" / EXTRACTOR / "parent.wav").is_file()
        assert not (restored / "artifacts" / "parent.wav").exists()

    def test_the_complete_marker_is_not_replayed(self, payload, key, tmp_path):
        entry = cache_store.store(tmp_path / "cache", key, payload)
        restored = tmp_path / "replayed"
        cache_store.restore(entry, restored)
        assert not (restored / cache_store.COMPLETE_MARKER).exists()

    def test_replaying_over_existing_output_does_not_fail(self, payload, key, tmp_path):
        entry = cache_store.store(tmp_path / "cache", key, payload)
        restored = tmp_path / "replayed"
        cache_store.restore(entry, restored)
        cache_store.restore(entry, restored)
        assert _tree(restored) == _tree(payload)

    def test_a_stored_entry_is_a_hit(self, payload, key, tmp_path):
        cache_store.store(tmp_path / "cache", key, payload)
        assert cache_store.lookup(tmp_path / "cache", key) is not None

    def test_a_different_config_hash_is_a_miss(self, payload, key, tmp_path):
        cache_store.store(tmp_path / "cache", key, payload)
        other = cache_store.CacheKey(EXTRACTOR, "0.1.0", "aaa", "changed")
        assert cache_store.lookup(tmp_path / "cache", other) is None

    def test_a_new_extractor_version_is_a_miss(self, payload, key, tmp_path):
        cache_store.store(tmp_path / "cache", key, payload)
        other = cache_store.CacheKey(EXTRACTOR, "0.2.0", "aaa", "bbb")
        assert cache_store.lookup(tmp_path / "cache", other) is None

    def test_a_directory_without_the_marker_is_a_miss(self, key, tmp_path):
        """That is the wreckage of a job killed mid-write, not a usable result."""
        entry = cache_store.entry_path(tmp_path / "cache", key)
        _write(entry / "features" / "x.parquet")
        assert cache_store.lookup(tmp_path / "cache", key) is None

    def test_storing_leaves_no_partial_directory(self, payload, key, tmp_path):
        cache_store.store(tmp_path / "cache", key, payload)
        assert list((tmp_path / "cache" / EXTRACTOR).glob("*.partial*")) == []

    def test_storing_twice_replaces_rather_than_nests(self, payload, key, tmp_path):
        cache_store.store(tmp_path / "cache", key, payload)
        entry = cache_store.store(tmp_path / "cache", key, payload)
        assert _tree(entry) == sorted(_tree(payload) + [cache_store.COMPLETE_MARKER])

    def test_caching_nothing_is_an_error(self, key, tmp_path):
        with pytest.raises(CacheCorruptError):
            cache_store.store(tmp_path / "cache", key, tmp_path / "not-there")

    def test_invalidate_clears_one_extractor(self, payload, key, tmp_path):
        cache_store.store(tmp_path / "cache", key, payload)
        assert cache_store.invalidate(tmp_path / "cache", extractor=EXTRACTOR) == 1
        assert cache_store.lookup(tmp_path / "cache", key) is None


class TestInputHashing:
    def test_touching_a_file_does_not_change_its_hash(self, tmp_path):
        """Copying a dataset to the cluster changes every mtime, and a cache that noticed
        would be thrown away on arrival."""
        path = _write(tmp_path / "a.wav", "content")
        before = cache_store.hash_file(path)
        os.utime(path, (0, 0))
        assert cache_store.hash_file(path) == before

    def test_changing_the_content_changes_the_hash(self, tmp_path):
        path = _write(tmp_path / "a.wav", "content")
        before = cache_store.hash_file(path)
        path.write_text("different", encoding="utf-8")
        assert cache_store.hash_file(path) != before

    def test_the_same_file_in_a_different_directory_hashes_the_same(self, tmp_path):
        """Absolute paths stay out for the same reason they stay out of the config hash."""
        left = _write(tmp_path / "laptop" / "a.wav", "content")
        right = _write(tmp_path / "cluster" / "a.wav", "content")
        assert cache_store.hash_inputs([left]) == cache_store.hash_inputs([right])

    def test_a_different_file_name_changes_the_hash(self, tmp_path):
        left = _write(tmp_path / "parent.wav", "content")
        right = _write(tmp_path / "child.wav", "content")
        assert cache_store.hash_inputs([left]) != cache_store.hash_inputs([right])

    def test_input_order_does_not_change_the_hash(self, tmp_path):
        a = _write(tmp_path / "a.wav", "one")
        b = _write(tmp_path / "b.wav", "two")
        assert cache_store.hash_inputs([a, b]) == cache_store.hash_inputs([b, a])

    def test_hashing_a_missing_file_is_reported(self, tmp_path):
        with pytest.raises(InputNotFoundError):
            cache_store.hash_file(tmp_path / "nope.wav")


class TestStaleArtifacts:
    def test_an_artifact_this_run_did_not_produce_is_removed(self, tmp_path, monkeypatch):
        monkeypatch.setattr(runner, "write_manifest", lambda *a, **k: None)
        layout = make_layout(tmp_path / "derivatives")
        stale = _write(layout.artifacts_dir(RECORDING, EXTRACTOR) / "owners", "{}")
        fresh = _write(tmp_path / "workspace" / "swaps.json", "[]")
        result = SimpleNamespace(
            rows=None, annotations=None, keypoints=None, body_model=None, segment_rows=None, specs=[], warnings=[],
            artifacts={"swaps": fresh},
        )
        runner._write_result(layout, RECORDING, EXTRACTOR, result, "exec-1", "cfg-1")
        assert not stale.exists()
        assert (layout.artifacts_dir(RECORDING, EXTRACTOR) / "swaps").is_file()


def _result(**given):
    return SimpleNamespace(**{
        "rows": None, "annotations": None, "keypoints": None, "body_model": None, "segment_rows": None, "specs": [], "warnings": [],
        "artifacts": {}, **given,
    })


def _codes(step, layer, label):
    from macaw.store.annotations import build_annotations

    intervals = pd.DataFrame({"t_start": [0.0], "t_end": [1.0], "label": [label]})
    return build_annotations(recording_id=RECORDING, tier=f"{step}_tier", layer=layer, annotator=step, intervals=intervals)


class TestAnnotationsPerStep:
    def test_two_steps_that_write_one_layer_both_keep_theirs(self, tmp_path, monkeypatch):
        from macaw.store.annotations import read_annotations

        monkeypatch.setattr(runner, "write_manifest", lambda *a, **k: None)
        layout = make_layout(tmp_path / "derivatives")
        for step in ("pose.kinematics", "pose.moving"):
            runner._write_result(layout, RECORDING, step, _result(annotations=_codes(step, "pose", "on")), "exec-1", "cfg-1")
        found = read_annotations(layout.annotations_path(RECORDING))
        assert sorted(found["annotator"]) == ["pose.kinematics", "pose.moving"]

    def test_a_rerun_that_codes_nothing_takes_away_the_codes_before(self, tmp_path, monkeypatch):
        monkeypatch.setattr(runner, "write_manifest", lambda *a, **k: None)
        layout = make_layout(tmp_path / "derivatives")
        step = "pose.moving"
        runner._write_result(layout, RECORDING, step, _result(annotations=_codes(step, "pose", "on")), "exec-1", "cfg-1")
        runner._write_result(layout, RECORDING, step, _result(annotations=pd.DataFrame()), "exec-2", "cfg-1")
        assert not layout.step_annotations_path(RECORDING, step).exists()

    def test_a_rerun_without_keypoints_or_body_model_takes_away_the_ones_before(self, tmp_path, monkeypatch):
        monkeypatch.setattr(runner, "write_manifest", lambda *a, **k: None)
        layout = make_layout(tmp_path / "derivatives")
        kept = [_write(layout.keypoints_path(RECORDING) / f"{EXTRACTOR}.parquet"), _write(layout.body_model_path(RECORDING) / f"{EXTRACTOR}.parquet")]
        runner._write_result(layout, RECORDING, EXTRACTOR, _result(), "exec-1", "cfg-1")
        assert not any(path.exists() for path in kept)


class TestUncachedSteps:
    @pytest.fixture
    def task(self, tmp_path, monkeypatch):
        """One step that writes an artifact, run through run_task with the cache on."""
        import macaw.extractors as extractors
        from macaw.config.loader import resolve_config, scaffold_project_config
        from macaw.extractors.base import Extractor, ExtractorResult
        from macaw.store.schema import Scale

        source = _write(tmp_path / "input.txt", "one")

        def step(cached, check):
            def run(self, recording, workspace):
                return ExtractorResult(rows=pd.DataFrame(), artifacts={"big.bin": _write(workspace / "big.bin", "frames")})

            return type("Step", (Extractor,), {
                "name": "step", "version": "0.1.0", "scale": Scale.RECORDING, "group": "test", "cached": cached,
                "check_available": check, "inputs_for": lambda self, recording: [source], "run": run,
            })

        monkeypatch.setattr(extractors, "_builtins_loaded", True)
        monkeypatch.setattr(runner, "build_recording", lambda recording_id, config: SimpleNamespace(recording_id=recording_id, subjects=[]))
        monkeypatch.setattr(runner, "hash_extractor_config", lambda config, name, prepared=None: "c")
        project = tmp_path / "project.yaml"
        scaffold_project_config(project, name="demo", raw_dir=tmp_path / "raw", output_dir=tmp_path / "out", roles=("parent", "child"))
        config = resolve_config(project)

        def run_step(cached, check=lambda self: None):
            monkeypatch.setattr(extractors, "_REGISTRY", {"step": step(cached, check)})
            runner.run_task(config, RECORDING, "step", "exec-1")
            layout = runner.layout_for(config)
            entries = list((runner._cache_root(config, layout) / "step").glob("*")) if runner._cache_root(config, layout).is_dir() else []
            return layout, entries

        return run_step

    def test_a_cached_step_keeps_a_copy(self, task):
        _, entries = task(True)
        assert entries

    def test_an_uncached_step_leaves_its_artifacts_and_no_copy(self, task):
        layout, entries = task(False)
        assert (layout.artifacts_dir(RECORDING, "step") / "big.bin").is_file()
        assert entries == []

    def test_a_step_without_rows_is_finished_on_disk_run_or_replayed(self, task):
        from macaw.execution.output_checker import completed_tasks

        layout, _ = task(True)
        rows = layout.long_table_path(RECORDING) / "step.parquet"
        assert f"{RECORDING}:step" in completed_tasks(layout.output_dir, [])
        assert read_long_table(rows).empty
        rows.unlink()
        task(True)
        assert f"{RECORDING}:step" in completed_tasks(layout.output_dir, [])

    def test_a_run_without_rows_replaces_the_rows_of_the_run_before(self, tmp_path, monkeypatch):
        monkeypatch.setattr(runner, "write_manifest", lambda *a, **k: None)
        layout = make_layout(tmp_path / "derivatives")
        earlier = build_long_rows(
            values=pd.DataFrame({"t_start": [0.0], "t_end": [1.0], "n": [3.0]}), recording_id=RECORDING, source=EXTRACTOR, scale=Scale.RECORDING,
        )
        result = SimpleNamespace(rows=earlier, annotations=None, keypoints=None, body_model=None, segment_rows=None, specs=[], warnings=[], artifacts={})
        runner._write_result(layout, RECORDING, EXTRACTOR, result, "exec-1", "cfg-1")
        assert len(read_long_table(layout.long_table_path(RECORDING))) == 1
        runner._write_result(layout, RECORDING, EXTRACTOR, SimpleNamespace(**{**vars(result), "rows": pd.DataFrame()}), "exec-2", "cfg-1")
        assert read_long_table(layout.long_table_path(RECORDING)).empty

    def test_a_hit_takes_away_what_an_earlier_run_left_and_the_entry_lacks(self, task):
        layout, _ = task(True)
        stale = _write(layout.step_annotations_path(RECORDING, "step"), "an earlier run's codes")

        def missing(self):
            raise RuntimeError("only a hit gets past this")

        task(True, missing)
        assert not stale.exists()
        assert (layout.artifacts_dir(RECORDING, "step") / "big.bin").is_file()

    def test_a_hit_does_not_check_the_steps_libraries(self, task):
        def missing(self):
            raise RuntimeError("the step's libraries are not installed here")

        task(True)
        layout, _ = task(True, missing)
        assert (layout.artifacts_dir(RECORDING, "step") / "big.bin").is_file()

    def test_a_miss_still_checks_them(self, task):
        def missing(self):
            raise RuntimeError("the step's libraries are not installed here")

        with pytest.raises(RuntimeError, match="not installed"):
            task(True, missing)
