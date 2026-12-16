from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from macaw.analysis.run import analyze, read_status
from macaw.cli.main import app as cli
from macaw.config.loader import resolve_config, scaffold_project_config
from macaw.exceptions import ConfigError
from macaw.extractors.prep import PREP_INFO_NAME, MediaPrepExtractor, PrepInfo
from macaw.project.layout import layout_for
from macaw.store.longtable import build_long_rows, concat_long_tables, write_long_table
from macaw.store.schema import Scale

TIMES = np.round(np.arange(0, 10, 0.1), 3)


@pytest.fixture
def project(tmp_path):
    for rid in ("001", "002"):
        raw = tmp_path / "raw" / rid
        raw.mkdir(parents=True)
        for who in ("parent", "child"):
            (raw / f"{rid}_{who}.wav").write_bytes(b"")
    path = tmp_path / "project.yaml"
    scaffold_project_config(path, name="demo", raw_dir=tmp_path / "raw", output_dir=tmp_path / "out", roles=("parent", "child"))
    (tmp_path / "segments.csv").write_text("recording,segment,start_s,end_s\n001,first half,0,5\n", encoding="utf-8")
    layout = layout_for(resolve_config(path))
    for rid, lag in (("001", 0), ("002", 5)):
        folder = layout.artifacts_dir(rid, MediaPrepExtractor.name)
        folder.mkdir(parents=True, exist_ok=True)
        prep = PrepInfo(recording_id=rid, t_origin_s=0.0, duration_s=10.0, sample_rate=16000)
        (folder / PREP_INFO_NAME).write_text(json.dumps(prep.to_dict()), encoding="utf-8")
        write_motion(layout, rid, np.sin(TIMES), np.sin(TIMES + lag))

    def settings(text: str) -> None:
        path.write_text(path.read_text(encoding="utf-8") + text, encoding="utf-8")

    return SimpleNamespace(path=path, layout=layout, settings=settings, scripts=tmp_path / "scripts")


def write_motion(layout, rid: str, parent, child) -> None:
    rows = [
        build_long_rows(
            recording_id=rid, source="motion.mea", scale=Scale.FRAME, subject_id=who, camera="room",
            values=pd.DataFrame({"t_start": TIMES, "t_end": TIMES + 0.1, "motion_energy": values}),
        )
        for who, values in (("parent", parent), ("child", child))
    ]
    write_long_table(concat_long_tables(rows), layout.long_table_path(rid))


def new_analysis(project, name: str = "movement_sync") -> None:
    result = CliRunner().invoke(cli, ["new-analysis", name, "-c", str(project.path)])
    assert result.exit_code == 0, result.output
    project.settings(f"analysis:\n  - name: {name}\n    method: {name}.{name}\n    feature: motion_energy\n")


def test_the_template_runs_on_each_recording_and_segment_and_says_what_its_columns_mean(project):
    new_analysis(project)
    result = CliRunner().invoke(cli, ["analyze", "-c", str(project.path)])
    assert result.exit_code == 0, result.output
    table = pd.read_csv(project.layout.analysis_dir / "movement_sync.csv", dtype={"recording_id": str})
    assert list(table.columns[:6]) == ["recording_id", "group_id", "session_id", "task", "run", "segment"]
    assert table[["recording_id", "segment"]].fillna("").values.tolist() == [["001", ""], ["001", "first half"], ["002", ""]]
    assert table["r"].iloc[0] == pytest.approx(1.0) and table["frames"].tolist() == [100, 50, 100]
    assert table["r"].iloc[2] == pytest.approx(np.corrcoef(np.sin(TIMES), np.sin(TIMES + 5))[0, 1])
    meaning = pd.read_csv(project.layout.analysis_dir / "movement_sync_dictionary.csv").set_index("column")
    assert "Pearson correlation" in meaning.loc["r", "meaning"] and meaning.loc["frames", "unit"] == "count"
    assert "segment" in meaning.index and "movement_sync.movement_sync" in meaning.loc["r", "step"]
    assert "1 rows" not in result.output and "movement_sync: 3 rows; 3 computed, 0 unchanged" in result.output


def test_a_part_runs_again_only_when_what_it_read_its_settings_or_its_code_change(project):
    new_analysis(project)
    first = analyze(project.path)[0]
    assert (first.computed, first.reused) == (3, 0)
    assert analyze(project.path)[0].reused == 3
    write_motion(project.layout, "002", np.cos(TIMES), np.sin(TIMES))
    again = analyze(project.path)[0]
    assert (again.computed, again.reused) == (1, 2)
    script = project.scripts / "movement_sync.py"
    script.write_text(script.read_text(encoding="utf-8") + "\n# edited\n", encoding="utf-8")
    assert analyze(project.path)[0].computed == 3
    text = project.path.read_text(encoding="utf-8").replace("feature: motion_energy", "feature: motion_energy_raw")
    project.path.write_text(text, encoding="utf-8")
    changed = analyze(project.path)[0]
    assert changed.computed == 3 and changed.rows == 0


def test_a_control_read_from_the_other_recordings_runs_again_when_they_change(project):
    project.scripts.mkdir()
    (project.scripts / "control.py").write_text(
        "def pairs(data):\n"
        "    own = data.features(['motion_energy'], scale='frame')\n"
        "    others = [other.features(['motion_energy'], scale='frame') for other in data.others()]\n"
        "    return {'frames': len(own), 'other_frames': sum(len(table) for table in others)}\n",
        encoding="utf-8",
    )
    project.settings("analysis:\n  - name: control\n    method: control.pairs\n")
    table = pd.read_csv(analyze(project.path)[0].table, dtype={"recording_id": str})
    # the segment is compared with the same segment elsewhere, which 002 lacks
    # one row per person and frame
    assert table[["recording_id", "frames", "other_frames"]].values.tolist() == [["001", 200, 200], ["001", 100, 0], ["002", 200, 200]]
    write_motion(project.layout, "002", np.cos(TIMES), np.sin(TIMES))
    assert analyze(project.path)[0].computed == 2


def test_a_failure_on_one_recording_leaves_the_others_and_names_the_line(project):
    project.scripts.mkdir()
    (project.scripts / "fails.py").write_text(
        "def picky(data):\n"
        "    if data.recording_id == '002':\n"
        "        raise ValueError('no good')\n"
        "    return {'n': 1}\n",
        encoding="utf-8",
    )
    project.settings("analysis:\n  - name: picky\n    method: fails.picky\n")
    result = CliRunner().invoke(cli, ["analyze", "-c", str(project.path)])
    assert result.exit_code == 1
    assert "picky failed on 002: ValueError: no good (line 3 of fails.py)" in result.output
    assert len(pd.read_csv(project.layout.analysis_dir / "picky.csv")) == 2
    assert read_status(project.layout, "picky")["failed"][0]["recording_id"] == "002"
    # a failed part is tried again on the next run
    again = analyze(project.path)[0]
    assert (again.reused, len(again.failed)) == (2, 1)


def test_settings_the_function_does_not_take_or_needs_are_said_before_it_runs(project):
    project.scripts.mkdir()
    (project.scripts / "strict.py").write_text("def windowed(data, window_s, step_s=1.0):\n    return None\n", encoding="utf-8")
    project.settings("analysis:\n  - name: windowed\n    method: strict.windowed\n    windw_s: 30\n")
    with pytest.raises(ConfigError, match="takes no windw_s; it takes window_s, step_s"):
        analyze(project.path)
    text = project.path.read_text(encoding="utf-8").replace("    windw_s: 30\n", "    step_s: 2\n")
    project.path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match="needs window_s"):
        analyze(project.path)


def test_two_entries_of_one_name_and_a_method_that_is_no_function_are_refused(project):
    project.settings("analysis:\n  - name: a\n    method: x.y\n  - name: a\n    method: x.z\n")
    with pytest.raises(ConfigError, match="two entries named a"):
        resolve_config(project.path)
    text = project.path.read_text(encoding="utf-8").replace("  - name: a\n    method: x.z\n", "").replace("method: x.y", "method: moving_together")
    project.path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match=r"method moving_together is not a built-in \(.*synchrony.*\) or file.function"):
        analyze(project.path)


def write_codes(project, rid: str, rows: list[tuple]) -> None:
    from macaw.store.annotations import write_annotations
    from macaw.store.schema import ANNOTATION_SCHEMA, coerce_frame

    frame = pd.DataFrame(rows, columns=["t_start", "t_end", "label", "annotator"]).assign(
        recording_id=rid, subject_id="child", tier="affect", layer="C", abstained=False, needs_review=False, group_id=rid,
        session_id=None, task=None, run=None, confidence=np.nan, execution_id="x", config_hash="x",
    )
    write_annotations(coerce_frame(frame, ANNOTATION_SCHEMA, "annotations"), project.layout.step_annotations_path(rid, "coding.import"))


def test_a_segment_reads_its_own_frames_and_codes_cut_at_its_edges(project):
    from macaw.analysis.data import RecordingData, Sources, Span

    write_codes(project, "001", [(0.5, 2.5, "happy", "ann"), (4.0, 7.0, "upset", "ann"), (8.0, 9.0, "happy", "ann")])
    sources = Sources(project.path, ["001", "002"])
    part = RecordingData(sources, Span("001", "first half", 0.0, 5.0))
    frames = part.features(["motion_energy"], scale="frame")
    assert frames["t_start"].max() < 5.0 and len(frames) == 100 and set(frames["segment"]) == {"first half"}
    codes = part.codes()
    assert codes[["t_start", "t_end", "label"]].values.tolist() == [[0.5, 2.5, "happy"], [4.0, 5.0, "upset"]]
    assert [read.what for read in part.reads] == ["context", "features", "codes"]


def test_the_methods_name_each_analysis_its_function_and_settings(project):
    from macaw.analysis.run import analyses_run
    from macaw.qc.boilerplate import _analysis

    new_analysis(project)
    analyze(project.path)
    found = analyses_run(resolve_config(project.path))
    assert found == [{
        "name": "movement_sync", "method": "movement_sync.movement_sync", "settings": {"feature": "motion_energy"}, "recordings": 2,
        "segmented": True,
    }]
    assert _analysis(found[0]) == (
        "The index movement_sync was computed for each of the two recordings and within each of its named segments from the "
        "measures described above by movement_sync.movement_sync, a function written for this study, with feature motion_energy."
    )


def test_a_run_brings_the_analyses_up_to_date_only_when_nothing_failed_or_waits(project, monkeypatch):
    from macaw.cli import analyze as analyze_command

    new_analysis(project)
    said = []
    monkeypatch.setattr(analyze_command.typer, "echo", said.append)
    config = resolve_config(project.path)
    analyze_command.bring_up_to_date(project.path, config, SimpleNamespace(n_failed=0, unfinished=[], waiting=["a gate"]))
    assert "analyses not run while steps failed" in said[-1] and not (project.layout.analysis_dir / "movement_sync.csv").exists()
    analyze_command.bring_up_to_date(project.path, config, SimpleNamespace(n_failed=0, unfinished=["004:pose.detect"], waiting=[]))
    assert "did not finish" in said[-1] and not (project.layout.analysis_dir / "movement_sync.csv").exists()
    analyze_command.bring_up_to_date(project.path, config, SimpleNamespace(n_failed=0, unfinished=[], waiting=[]))
    assert (project.layout.analysis_dir / "movement_sync.csv").exists() and "3 computed" in said[-1]


def test_where_each_analysis_stands_follows_its_settings_its_results_and_what_it_reads(project):
    import os

    from macaw.analysis.status import standing

    new_analysis(project)
    assert [entry["state"] for entry in standing(resolve_config(project.path))] == ["not run"]
    analyze(project.path)
    assert [entry["state"] for entry in standing(resolve_config(project.path))] == ["current"]
    later = os.stat(project.path).st_mtime_ns + 10**9
    write_motion(project.layout, "002", np.cos(TIMES), np.sin(TIMES))
    for path in project.layout.long_table_path("002").iterdir():
        os.utime(path, ns=(later, later))
    entry = standing(resolve_config(project.path))[0]
    assert entry["state"] == "changed" and "results it may read" in entry["why"]
    analyze(project.path)
    text = project.path.read_text(encoding="utf-8").replace("feature: motion_energy", "feature: wrist_speed")
    project.path.write_text(text, encoding="utf-8")
    entry = standing(resolve_config(project.path))[0]
    assert entry["state"] == "changed" and "settings or its function" in entry["why"]


def test_the_page_lists_each_analysis_and_shows_its_table(project):
    from macaw.analysis.status import standing
    from macaw.interface.pages import analysis, overview

    assert "No analyses in the settings yet" in str(analysis.listing([]))
    assert overview.analyses_tile(resolve_config(project.path)) == []
    new_analysis(project)
    analyze(project.path)
    config = resolve_config(project.path)
    found = standing(config)
    shown = str(analysis.listing(found))
    assert "movement_sync.movement_sync" in shown and "feature motion_energy" in shown and "current" in shown
    table = str(analysis.shown_table(found[0]))
    assert "Open its dictionary" in table and "first half" in table and "'1'" in table
    tile = str(overview.analyses_tile(config))
    assert "1 of 1" in tile and "all up to date" in tile


def test_a_table_named_as_its_group_is_read_and_a_segment_keeps_the_rows_starting_inside(project):
    from macaw.analysis.data import RecordingData, Sources, Span
    from macaw.store import _io
    from macaw.turns.segmentation import TURN_SCHEMA, TURNS_NAME, TurnStructureExtractor

    turns = pd.DataFrame({
        "recording_id": "001", "subject_id": ["parent", "child", "parent"], "turn_index": [0, 0, 1], "t_start": [1.0, 4.5, 7.0],
        "t_end": [4.0, 6.0, 9.0], "n_utterances": 1, "n_words": 3, "text": "hello there you", "within": False,
    })
    folder = project.layout.artifacts_dir("001", TurnStructureExtractor.name)
    folder.mkdir(parents=True, exist_ok=True)
    _io.write_file(turns, folder / TURNS_NAME, TURN_SCHEMA, "turns")
    sources = Sources(project.path, ["001", "002"])
    assert len(RecordingData(sources, Span("001", None, 0.0, 10.0)).table("turns")) == 3
    assert RecordingData(sources, Span("001", "first half", 0.0, 5.0)).table("turns")["t_start"].tolist() == [1.0, 4.5]


def test_a_sequence_of_codes_starts_at_the_segment_and_leaves_cut_cells_without_a_state(project):
    from macaw.analysis.data import RecordingData, Sources, Span

    write_codes(project, "001", [(0.5, 2.5, "happy", "ann"), (3.0, 4.0, "upset", "ann")])
    sources = Sources(project.path, ["001", "002"])
    part = RecordingData(sources, Span("001", "first half", 0.0, 5.0))
    found = part.sequence("codes")
    assert found["t"].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0] and found["state"].tolist() == ["happy", "happy", "happy", "upset", "none"]
    assert set(found["series"]) == {"child|affect|ann"} and part.reads[-1].what == "sequence"
    sources._small[("cuts", "001")] = [(1.0, 2.6)]
    cut = RecordingData(sources, Span("001", "first half", 0.0, 5.0)).sequence("codes")["state"]
    assert cut[0] == "happy" and cut[1:3].isna().all() and cut[3] == "upset"
    assert part.sequence("speech").empty
    with pytest.raises(Exception, match="no sequence of words"):
        part.sequence("words")


def test_the_projects_qc_page_says_where_each_analysis_stands_and_what_failed(project):
    from macaw.qc.report import write_project_report

    project.scripts.mkdir()
    (project.scripts / "fails.py").write_text(
        "def picky(data):\n    if data.recording_id == '002':\n        raise ValueError('a <bad> value')\n    return {'n': 1}\n",
        encoding="utf-8",
    )
    project.settings("analysis:\n  - name: picky\n    method: fails.picky\n")
    analyze(project.path)
    page = write_project_report(resolve_config(project.path), {}).read_text(encoding="utf-8")
    assert 'id="Analyses"' in page and "fails.picky" in page
    assert "002: ValueError: a &lt;bad&gt; value (line 3 of fails.py)" in page and "failed" in page


def test_the_page_runs_the_analyses_in_the_background_and_shows_their_output(project):
    from macaw.interface.pages import analysis

    new_analysis(project)
    assert analysis.started_state(project.path) is None and analysis.progress(project.path) is None
    assert analysis.start(project.path) is None
    started = analysis._STARTED[str(project.path)]
    assert analysis.started_state(project.path).endswith(("running", "exit 0"))
    started.process.wait(timeout=180)
    assert analysis.started_state(project.path).endswith("exit 0")
    shown = str(analysis.progress(project.path))
    assert "finished" in shown and "movement_sync: 3 rows; 3 computed" in shown
    assert (project.layout.analysis_dir / "movement_sync.csv").is_file()


def test_two_coders_of_one_tier_make_two_series_and_one_can_be_chosen(project):
    from macaw.analysis.data import RecordingData, Sources, Span

    write_codes(project, "001", [(0.0, 2.0, "happy", "coder"), (4.0, 6.0, "upset", "coder"), (0.0, 2.0, "upset", "judge"), (2.0, 6.0, "neutral", "judge")])
    part = RecordingData(Sources(project.path), Span("001", None, 0.0, 6.0))
    found = part.sequence("codes", 2.0)
    assert found.groupby("series")["state"].apply(list).to_dict() == {
        "child|affect|coder": ["happy", "none", "upset"], "child|affect|judge": ["upset", "neutral", "neutral"],
    }
    assert set(part.sequence("codes", 2.0, annotator="judge")["series"]) == {"child|affect|judge"}


def test_a_part_runs_again_when_its_span_or_cut_stretches_change_though_its_reads_do_not(project):
    project.scripts.mkdir()
    (project.scripts / "span.py").write_text(
        "def kept(data):\n    return {'kept_s': data.end_s - data.start_s - sum(b - a for a, b in data.cuts)}\n", encoding="utf-8"
    )
    project.settings("analysis:\n  - name: span\n    method: span.kept\n")
    assert analyze(project.path)[0].computed == 3
    segments = project.path.parent / "segments.csv"
    segments.write_text("recording,segment,start_s,end_s\n001,first half,0,6.5\n", encoding="utf-8")
    again = analyze(project.path)[0]
    assert (again.computed, again.reused) == (1, 2)
    folder = project.layout.artifacts_dir("001", MediaPrepExtractor.name)
    prep = PrepInfo(recording_id="001", t_origin_s=0.0, duration_s=10.0, sample_rate=16000, cuts=[[2.0, 4.0]])
    (folder / PREP_INFO_NAME).write_text(json.dumps(prep.to_dict()), encoding="utf-8")
    cut = analyze(project.path)[0]
    table = pd.read_csv(cut.table, dtype={"recording_id": str})
    assert cut.computed == 2 and table["kept_s"].tolist() == [8.0, 4.5, 10.0]


def test_a_control_runs_again_when_the_other_recordings_it_is_offered_change(project):
    project.scripts.mkdir()
    (project.scripts / "control.py").write_text(
        "def count(data):\n    return {'others': len(list(data.others()))}\n", encoding="utf-8"
    )
    project.settings("analysis:\n  - name: control\n    method: control.count\n")
    analyze(project.path)
    (project.path.parent / "segments.csv").write_text(
        "recording,segment,start_s,end_s\n001,first half,0,5\n002,first half,0,5\n", encoding="utf-8"
    )
    table = pd.read_csv(analyze(project.path)[0].table, dtype={"recording_id": str})
    assert table[["recording_id", "others"]].values.tolist() == [["001", 1], ["001", 1], ["002", 1], ["002", 1]]


def test_on_the_whole_recording_a_table_keeps_rows_with_no_time(project):
    from macaw.analysis.data import RecordingData, Sources, Span

    folder = project.layout.qc_dir("001")
    folder.mkdir(parents=True, exist_ok=True)
    said = [{"check": "a", "severity": "warn", "message": "whole", "t_start": None}, {"check": "b", "severity": "info", "message": "at 7", "t_start": 7.0}]
    (folder / "warnings.json").write_text(json.dumps(said), encoding="utf-8")
    sources = Sources(project.path)
    assert RecordingData(sources, Span("001", None, 0.0, 10.0)).table("warnings")["message"].tolist() == ["whole", "at 7"]
    assert RecordingData(sources, Span("001", "first half", 0.0, 5.0)).table("warnings").empty


def test_a_torn_part_file_or_a_read_that_now_fails_costs_only_that_part(project):
    new_analysis(project)
    analyze(project.path)
    torn = next((project.layout.analysis_dir / ".parts" / "movement_sync").glob("001.json"))
    torn.write_text('{"key": "', encoding="utf-8")
    again = analyze(project.path)[0]
    assert (again.computed, again.reused, again.failed) == (1, 2, [])
    # a second camera with the same measure makes the wide table that 002's part read fail
    rows = [
        build_long_rows(
            recording_id="002", source="motion.mea", scale=Scale.FRAME, subject_id="parent", camera=camera,
            values=pd.DataFrame({"t_start": TIMES, "t_end": TIMES + 0.1, "motion_energy": np.sin(TIMES)}),
        )
        for camera in ("room", "door")
    ]
    write_long_table(concat_long_tables(rows), project.layout.long_table_path("002"))
    project.path.write_text(project.path.read_text(encoding="utf-8") + "  - name: later\n    method: movement_sync.movement_sync\n    feature: motion_energy\n", encoding="utf-8")
    first, later = analyze(project.path)
    assert [failure["recording_id"] for failure in first.failed] == ["002"] and first.reused == 2 and later.table.is_file()


def test_a_result_that_cannot_be_kept_fails_its_part_and_a_named_index_becomes_a_column(project):
    project.scripts.mkdir()
    (project.scripts / "mixed.py").write_text(
        "import pandas as pd\n"
        "def level(data):\n"
        "    return pd.DataFrame({'level': [1, 'high'] if data.recording_id == '002' else [1, 2]})\n"
        "def means(data):\n"
        "    frames = data.features(['motion_energy'], scale='frame')\n"
        "    return frames.groupby('subject_id')[['motion_energy']].mean()\n",
        encoding="utf-8",
    )
    project.settings("analysis:\n  - name: level\n    method: mixed.level\n  - name: means\n    method: mixed.means\n")
    level, means = analyze(project.path)
    assert [(failure["recording_id"], "one kind" in failure["error"]) for failure in level.failed] == [("002", True)]
    assert len(pd.read_csv(level.table)) == 4
    table = pd.read_csv(means.table, dtype={"recording_id": str})
    assert table.loc[table["segment"].isna(), ["recording_id", "subject_id"]].values.tolist() == [["001", "child"], ["001", "parent"], ["002", "child"], ["002", "parent"]]


def test_every_analysis_is_checked_before_any_runs_and_unknown_recordings_and_reserved_arguments_are_refused(project):
    project.scripts.mkdir()
    (project.scripts / "two.py").write_text(
        "def fine(data):\n    return {'n': 1}\n"
        "def windowed(data, window_s):\n    return None\n"
        "def correlate(data, method='pearson'):\n    return None\n",
        encoding="utf-8",
    )
    project.settings("analysis:\n  - name: fine\n    method: two.fine\n  - name: windowed\n    method: two.windowed\n    windw_s: 3\n")
    with pytest.raises(ConfigError, match="takes no windw_s"):
        analyze(project.path)
    assert not (project.layout.analysis_dir / "fine.csv").exists()
    with pytest.raises(ConfigError, match="no recording 0001"):
        analyze(project.path, ["0001"], ["fine"])
    project.settings("  - name: correlate\n    method: two.correlate\n")
    with pytest.raises(ConfigError, match="has an argument method"):
        analyze(project.path, names=["correlate"])


def test_the_methods_say_the_settings_the_table_was_made_with_and_count_a_recording_whose_segment_failed(project):
    from macaw.analysis.run import analyses_run

    project.scripts.mkdir()
    (project.scripts / "some.py").write_text(
        "def picky(data, level=1):\n    if data.segment:\n        raise ValueError('no')\n    return {'n': level}\n", encoding="utf-8"
    )
    project.settings("analysis:\n  - name: picky\n    method: some.picky\n    level: 2\n")
    analyze(project.path)
    project.path.write_text(project.path.read_text(encoding="utf-8").replace("level: 2", "level: 3"), encoding="utf-8")
    found = analyses_run(resolve_config(project.path))
    assert found == [{"name": "picky", "method": "some.picky", "settings": {"level": 2}, "recordings": 2, "segmented": False}]


def test_a_run_given_another_output_folder_runs_the_analyses_there(project, monkeypatch, tmp_path):
    import shutil

    from macaw.cli import analyze as analyze_command

    new_analysis(project)
    elsewhere = tmp_path / "elsewhere"
    shutil.copytree(project.layout.output_dir, elsewhere)
    monkeypatch.setattr(analyze_command.typer, "echo", lambda *_: None)
    config = resolve_config(project.path, output_dir=elsewhere)
    analyze_command.bring_up_to_date(project.path, config, SimpleNamespace(n_failed=0, unfinished=[], waiting=[]), {"output_dir": elsewhere})
    assert (elsewhere / "analysis" / "movement_sync.csv").is_file() and not (project.layout.analysis_dir / "movement_sync.csv").exists()


def test_where_each_analysis_stands_notices_new_recordings_a_partial_run_and_new_warnings(project):
    import os

    from macaw.analysis.status import standing

    new_analysis(project)
    analyze(project.path, ["001"])
    entry = standing(resolve_config(project.path))[0]
    assert entry["state"] == "changed" and "1 of the 2 recordings" in entry["why"]
    analyze(project.path)
    folder = project.layout.qc_dir("001")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "warnings.json").write_text("[]", encoding="utf-8")
    later = os.stat(project.path).st_mtime_ns + 10**9
    os.utime(folder / "warnings.json", ns=(later, later))
    assert standing(resolve_config(project.path))[0]["state"] == "changed"
    analyze(project.path)
    raw = project.path.parent / "raw" / "003"
    raw.mkdir()
    for who in ("parent", "child"):
        (raw / f"003_{who}.wav").write_bytes(b"")
    entry = standing(resolve_config(project.path))[0]
    assert entry["state"] == "changed" and "recordings were added" in entry["why"]


def test_analyses_wait_for_a_run_writing_the_same_results_and_the_page_says_so(project):
    from macaw.exceptions import MacawError
    from macaw.execution.lock import run_lock
    from macaw.interface.pages import analysis

    new_analysis(project)
    with run_lock(project.layout.output_dir):
        with pytest.raises(MacawError, match="another macaw run"):
            analyze(project.path)
    busy = SimpleNamespace(process=SimpleNamespace(poll=lambda: None))
    monkey = {str(project.path): busy}
    from macaw.interface.pages import run as run_page

    original = dict(run_page._CURRENT)
    run_page._CURRENT.update(monkey)
    try:
        assert "A run is going" in str(analysis.start(project.path))
    finally:
        run_page._CURRENT.clear()
        run_page._CURRENT.update(original)


def test_the_page_keeps_leading_zeros_and_the_tile_counts_an_analysis_that_cannot_run(project):
    from macaw.analysis.status import standing
    from macaw.interface.pages import analysis, overview

    new_analysis(project)
    analyze(project.path)
    project.settings("  - name: gone\n    method: missing.function\n")
    config = resolve_config(project.path)
    table = str(analysis.shown_table(standing(config)[0]))
    assert "Td('001'), Td('001')" in table
    assert "1 cannot run" in str(overview.analyses_tile(config))


def test_tables_past_the_memory_budget_are_read_again_when_wanted(project, monkeypatch):
    from macaw.analysis import data
    from macaw.analysis.data import RecordingData, Sources, Span

    monkeypatch.setattr(data, "MEMORY_BUDGET", 1)
    sources = Sources(project.path)
    first = RecordingData(sources, Span("001", None, 0.0, 10.0)).features(["motion_energy"], scale="frame")
    RecordingData(sources, Span("002", None, 0.0, 10.0)).features(["motion_energy"], scale="frame")
    assert len(sources._frames) == 1
    assert RecordingData(sources, Span("001", None, 0.0, 10.0)).features(["motion_energy"], scale="frame").equals(first)
