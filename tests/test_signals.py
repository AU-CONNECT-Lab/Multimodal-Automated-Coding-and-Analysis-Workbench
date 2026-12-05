from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from macaw.exceptions import ConfigError, InputNotFoundError, UnreadableSignalError

pytest.importorskip("h5py")


def write_snirf(path, *, unit="s", start=0.0, rate=10.0, n=50, spacing=False, haemo=False, columnar=False):
    """A small SNIRF file: two channels, a two-row and a one-row marker, and a gyroscope axis at twice the rate."""
    import h5py

    per_s = {"s": 1.0, "ms": 1000.0}[unit]
    times = start + np.arange(n) / rate
    labels = [(1, 1, 0, 99999, "HbO"), (1, 1, 0, 99999, "HbR")] if haemo else [(1, 1, 1, 1, ""), (1, 1, 2, 1, "")]
    with h5py.File(path, "w") as handle:
        handle["formatVersion"] = "1.1"
        nirs = handle.create_group("nirs")
        tags = nirs.create_group("metaDataTags")
        tags["TimeUnit"] = unit
        tags["MeasurementDate"] = "2020-01-01"
        tags["MeasurementTime"] = "10:00:00"
        data = nirs.create_group("data1")
        data["dataTimeSeries"] = np.column_stack([np.sin(times), np.cos(times)])
        data["time"] = np.array([start * per_s, per_s / rate]) if spacing else times * per_s
        if columnar:
            lists = data.create_group("measurementLists")
            for index, key in enumerate(("sourceIndex", "detectorIndex", "wavelengthIndex", "dataType")):
                lists[key] = np.array([label[index] for label in labels])
            lists["dataTypeLabel"] = np.array([label[4].encode() for label in labels])
        else:
            for number, (source, detector, wavelength, kind, label) in enumerate(labels, start=1):
                item = data.create_group(f"measurementList{number}")
                item["sourceIndex"], item["detectorIndex"], item["wavelengthIndex"], item["dataType"] = source, detector, wavelength, kind
                if label:
                    item["dataTypeLabel"] = label
        nirs.create_group("probe")["wavelengths"] = np.array([760.0, 850.0])
        first = nirs.create_group("stim1")
        first["name"], first["data"] = "start", np.array([[2.0 * per_s, 1.0 * per_s, 1.0], [3.0 * per_s, 0.5 * per_s, 1.0]])
        second = nirs.create_group("stim2")
        second["name"], second["data"] = "end", np.array([4.0 * per_s, 0.0, 1.0])
        aux = nirs.create_group("aux1")
        aux["name"], aux["dataUnit"] = "GYRO_X_1", "deg/s"
        aux["dataTimeSeries"] = np.arange(2 * n, dtype=float)
        aux["time"] = (start + np.arange(2 * n) / (2 * rate)) * per_s
    return path


@pytest.fixture
def project(tmp_path):
    from macaw.config.loader import scaffold_project_config

    (tmp_path / "raw").mkdir()
    path = tmp_path / "project.yaml"
    scaffold_project_config(path, name="demo", raw_dir=tmp_path / "raw", output_dir=tmp_path / "out", roles=("parent", "child"))
    return path


def test_a_snirf_file_gives_its_channels_markers_and_aux_on_its_own_clock(tmp_path):
    from macaw.signals.snirf import read_snirf

    found = read_snirf(write_snirf(tmp_path / "a.snirf", start=5.0))
    assert found.channels == ["S1_D1 760", "S1_D1 850"] and found.kinds == ["raw", "raw"]
    assert found.times[0] == pytest.approx(5.0) and found.rate_hz == pytest.approx(10.0)
    assert found.data.shape == (50, 2)
    assert found.markers.to_dict("list") == {"name": ["start", "start", "end"], "onset": [2.0, 3.0, 4.0], "duration": [1.0, 0.5, 0.0]}
    gyro = found.aux["GYRO_X_1"]
    assert gyro.unit == "deg/s" and gyro.times[1] - gyro.times[0] == pytest.approx(0.05)
    assert found.started == "2020-01-01T10:00:00"


def test_milliseconds_and_the_start_and_spacing_form_come_out_in_seconds(tmp_path):
    from macaw.signals.snirf import read_snirf

    seconds = read_snirf(write_snirf(tmp_path / "s.snirf", start=1.0))
    for name, kwargs in (("ms.snirf", {"unit": "ms"}), ("spacing.snirf", {"spacing": True}), ("both.snirf", {"unit": "ms", "spacing": True})):
        found = read_snirf(write_snirf(tmp_path / name, start=1.0, **kwargs))
        assert found.times == pytest.approx(seconds.times), name
        assert found.markers["onset"].tolist() == pytest.approx([2.0, 3.0, 4.0]), name
        assert found.markers["duration"].tolist() == pytest.approx([1.0, 0.5, 0.0]), name
        assert found.aux["GYRO_X_1"].times == pytest.approx(seconds.aux["GYRO_X_1"].times), name


def test_haemoglobin_is_named_by_its_label_in_either_form_of_the_channel_list(tmp_path):
    from macaw.signals.snirf import read_snirf

    for columnar in (False, True):
        found = read_snirf(write_snirf(tmp_path / f"h{columnar}.snirf", haemo=True, columnar=columnar))
        assert found.channels == ["S1_D1 hbo", "S1_D1 hbr"] and found.kinds == ["hbo", "hbr"]


def test_a_file_that_is_not_snirf_says_so(tmp_path):
    from macaw.signals.snirf import read_snirf

    (tmp_path / "x.snirf").write_text("not hdf5", encoding="utf-8")
    with pytest.raises(UnreadableSignalError, match="not a SNIRF file"):
        read_snirf(tmp_path / "x.snirf")


def test_the_signals_table_is_read_and_checked(project, tmp_path):
    from macaw.config.loader import resolve_config
    from macaw.signals.table import read_signals

    config = resolve_config(project)
    assert read_signals(config) == {}
    elsewhere = (tmp_path / "elsewhere" / "parent.snirf").resolve()
    (tmp_path / "signals.csv").write_text(
        f"recording,person,stage,file\n003,child,raw,nirs/child.snirf\n003,parent,,{elsewhere}\n003,,wtc,dyad.snirf\n", encoding="utf-8"
    )
    found = read_signals(config)["003"]
    assert [(item.person, item.stage, item.key) for item in found] == [
        ("child", "raw", "child_raw"), ("parent", "raw", "parent_raw"), (None, "wtc", "all_wtc"),
    ]
    assert found[0].path == (tmp_path / "nirs" / "child.snirf").resolve() and found[1].path == elsewhere
    for text, reason in (
        ("003,uncle,raw,a.snirf", "not one of project.roles"),
        ("003,child,pre proc,a.snirf", "should be letters"),
        ("003,child,raw,", "no file"),
        ("003,child,raw,a.snirf\n003,child,,b.snirf", "given twice"),
    ):
        (tmp_path / "signals.csv").write_text("recording,person,stage,file\n" + text + "\n", encoding="utf-8")
        with pytest.raises(ConfigError, match=reason):
            read_signals(config)
    # stage raw_a and stage raw's stream a would write the same tables
    (tmp_path / "signals.csv").write_text("recording,person,stage,file,stream\n003,,raw_a,a.snirf,\n003,,raw,b.xdf,a\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="all_raw_a is also the name of a.snirf"):
        read_signals(config)
    (tmp_path / "signals.csv").write_text("recording,person,file\n003,child,a.snirf\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="no stage column"):
        read_signals(config)
    # a recording the project does not have is a typo, said before the run
    from macaw.signals.read import SignalReadExtractor

    (tmp_path / "signals.csv").write_text("recording,person,stage,file\n03,child,raw,a.snirf\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="does not have: 03"):
        SignalReadExtractor(config).check_available()


def test_the_read_step_keeps_each_file_on_its_own_clock(project, tmp_path):
    from macaw.config.loader import resolve_config
    from macaw.extractors import get_extractor
    from macaw.project.recording import Recording
    from macaw.signals.read import SignalReadExtractor, aux_name, info_name, samples_name
    from macaw.signals.table import signal_files

    config = resolve_config(project)
    assert get_extractor("signals.read") is SignalReadExtractor
    assert not SignalReadExtractor.wanted_by_default(config)
    (tmp_path / "nirs").mkdir()
    write_snirf(tmp_path / "nirs" / "child.snirf", start=5.0)
    (tmp_path / "signals.csv").write_text("recording,person,stage,file\n003,child,raw,nirs/child.snirf\n", encoding="utf-8")
    assert SignalReadExtractor.wanted_by_default(config)
    step, recording = SignalReadExtractor(config), Recording(recording_id="003", root=tmp_path)
    assert step.inputs_for(recording) == [(tmp_path / "nirs" / "child.snirf").resolve()]
    work = tmp_path / "work"
    work.mkdir()
    result = step.run(recording, work)
    (item,) = signal_files(config, "003")
    samples = pd.read_parquet(result.artifacts[samples_name(item)])
    assert list(samples.columns) == ["time", "S1_D1 760", "S1_D1 850"] and samples["time"].iloc[0] == pytest.approx(5.0)
    assert set(pd.read_parquet(result.artifacts[aux_name(item)])["aux"]) == {"GYRO_X_1"}
    info = json.loads(result.artifacts[info_name(item)].read_text(encoding="utf-8"))
    assert info["person"] == "child" and info["started"] == "2020-01-01T10:00:00" and info["rate_hz"] == pytest.approx(10.0)
    assert [marker["name"] for marker in info["markers"]] == ["start", "start", "end"]
    assert result.warnings == []
    (tmp_path / "signals.csv").write_text("recording,person,stage,file\n003,child,raw,nirs/gone.snirf\n", encoding="utf-8")
    with pytest.raises(InputNotFoundError, match="signals.csv"):
        step.run(recording, work)


def test_a_table_out_of_time_order_is_read_in_it(tmp_path):
    from macaw.signals.tables import read_table

    # two exports joined, the later one first
    pd.DataFrame({"time": [2.0, 3.0, 0.0, 1.0], "hr": [12.0, 13.0, 10.0, 11.0], "event": ["", "b", "a", ""]}).to_csv(tmp_path / "hr.csv", index=False)
    found, _ = read_table(tmp_path / "hr.csv")
    assert found.times.tolist() == [0.0, 1.0, 2.0, 3.0] and found.data[:, 0].tolist() == [10.0, 11.0, 12.0, 13.0]
    assert found.markers["name"].tolist() == ["a", "b"]


@pytest.mark.parametrize("group,copy", [("nirs2", "nirs"), ("data2", "nirs/data1")])
def test_a_snirf_holding_two_measurements_is_refused_not_read_as_its_first(tmp_path, group, copy):
    import h5py

    from macaw.exceptions import UnreadableSignalError
    from macaw.signals.snirf import read_snirf

    path = write_snirf(tmp_path / "hyper.snirf")
    with h5py.File(path, "a") as handle:
        parent = handle if group.startswith("nirs") else handle["nirs"]
        handle.copy(handle[copy], parent, name=group)
    with pytest.raises(UnreadableSignalError, match=f"holds 2 .*{group}"):
        read_snirf(path)


def test_the_readers_versions_decide_the_read():
    from macaw.signals.read import SignalReadExtractor

    assert {"pyxdf", "h5py"} <= set(SignalReadExtractor.packages)


def test_a_trigger_column_gives_an_event_where_the_code_starts(tmp_path):
    from macaw.signals.tables import read_table

    # 0 between triggers, each trigger held for a few rows, as a device's trigger channel writes it
    codes = [0, 0, 5, 5, 5, 0, 7, 7, 0, 5]
    pd.DataFrame({"time": np.arange(10) / 10, "hr": 1.0, "event": codes}).to_csv(tmp_path / "t.csv", index=False)
    found, _ = read_table(tmp_path / "t.csv")
    assert found.markers[["name", "onset"]].values.tolist() == [["5", 0.2], ["7", 0.6], ["5", 0.9]]


def test_a_channel_s_unit_is_read_as_the_file_states_it(tmp_path):
    import h5py

    from macaw.signals.snirf import read_snirf
    from macaw.signals.xdf import channel_units

    path = write_snirf(tmp_path / "hb.snirf", haemo=True)
    with h5py.File(path, "a") as handle:
        handle["nirs/data1/measurementList1/dataUnit"] = "uM"
    # the second channel states none
    assert read_snirf(path).units == ["uM", ""]
    described = {"desc": [{"channels": [{"channel": [{"label": ["HbO"], "unit": ["mM"]}, {"label": ["HbR"]}]}]}]}
    assert channel_units(described, 2) == ["mM", ""] and channel_units({}, 2) == ["", ""]


def write_bids_physio(folder, *, events=True):
    """A pulse and a respiration trace at 50 Hz starting 2 s before the run, and the run's events beside them."""
    import gzip

    folder.mkdir(parents=True, exist_ok=True)
    name = "sub-01_task-play_run-1_recording-cardiac_physio"
    rows = "".join(f"{np.sin(k / 10):.4f}\t{k % 7}\tn/a\n" for k in range(500))
    with gzip.open(folder / f"{name}.tsv.gz", "wt", encoding="utf-8") as handle:
        handle.write(rows)
    (folder / f"{name}.json").write_text(json.dumps({
        "SamplingFrequency": 50, "StartTime": -2.0, "Columns": ["cardiac", "respiratory", "note"], "cardiac": {"Units": "mV"}}),
        encoding="utf-8")
    if events:
        (folder / "sub-01_task-play_run-1_events.tsv").write_text(
            "onset\tduration\ttrial_type\tvalue\n1.5\t2\tblocks\t3\n4.0\tn/a\tn/a\t12\n3.0\t1\tn/a\tn/a\n", encoding="utf-8")
    return folder / f"{name}.tsv.gz"


def test_a_bids_physiological_recording_is_read_from_its_json_with_the_runs_events(project, tmp_path):
    from macaw.config.loader import resolve_config
    from macaw.project.recording import Recording
    from macaw.signals.bids_physio import read_bids_physio
    from macaw.signals.read import BIDS_PHYSIO, SignalReadExtractor, info_name, samples_name
    from macaw.signals.table import signal_files

    path = write_bids_physio(tmp_path / "beh")
    found, skipped = read_bids_physio(path)
    # counted from the run's start, as its events are
    assert found.times[0] == pytest.approx(-2.0) and found.times[1] - found.times[0] == pytest.approx(0.02) and len(found.times) == 500
    assert found.channels == ["cardiac", "respiratory"] and found.units == ["mV", ""] and skipped == ["note"]
    assert found.markers.values.tolist() == [["blocks", 1.5, 2.0], ["event", 3.0, 1.0], ["12", 4.0, 0.0]]
    assert read_bids_physio(write_bids_physio(tmp_path / "alone", events=False))[0].markers.empty

    config = resolve_config(project)
    (tmp_path / "signals.csv").write_text(f"recording,person,stage,file\n003,child,raw,{path.relative_to(tmp_path).as_posix()}\n", encoding="utf-8")
    step, recording = SignalReadExtractor(config), Recording(recording_id="003", root=tmp_path)
    # the notes and the run's events decide the read as much as the samples do
    assert {item.name for item in step.inputs_for(recording)} == {path.name, "sub-01_task-play_run-1_recording-cardiac_physio.json",
                                                                  "sub-01_task-play_run-1_events.tsv"}
    (tmp_path / "work").mkdir()
    result = step.run(recording, tmp_path / "work")
    (item,) = signal_files(config, "003")
    assert list(pd.read_parquet(result.artifacts[samples_name(item)]).columns) == ["time", "cardiac", "respiratory"]
    info = json.loads(result.artifacts[info_name(item)].read_text(encoding="utf-8"))
    assert info["format"] == BIDS_PHYSIO and [m["name"] for m in info["markers"]] == ["blocks", "event", "12"]
    assert any("note hold no numbers" in warning.message for warning in result.warnings)


def test_a_bids_recording_without_its_json_or_with_too_few_columns_says_so(tmp_path):
    from macaw.signals.bids_physio import read_bids_physio, sidecar

    path = write_bids_physio(tmp_path)
    notes = json.loads(sidecar(path).read_text(encoding="utf-8"))
    sidecar(path).write_text(json.dumps({**notes, "Columns": ["cardiac", "respiratory"]}), encoding="utf-8")
    with pytest.raises(UnreadableSignalError, match="has 3 columns, but .* names 2"):
        read_bids_physio(path)
    sidecar(path).unlink()
    with pytest.raises(UnreadableSignalError, match="no .*_physio.json beside it"):
        read_bids_physio(path)


def test_a_table_named_as_bids_names_a_recording_but_without_its_json_is_read_as_a_table(project, tmp_path):
    from macaw.config.loader import resolve_config
    from macaw.project.recording import Recording
    from macaw.signals.read import TABLE, SignalReadExtractor

    (tmp_path / "dyad01_physio.tsv").write_text("time\tecg\n0.0\t0.1\n0.5\t0.2\n1.0\t0.3\n", encoding="utf-8")
    config = resolve_config(project)
    (tmp_path / "signals.csv").write_text("recording,person,stage,file\n003,child,raw,dyad01_physio.tsv\n", encoding="utf-8")
    step, recording = SignalReadExtractor(config), Recording(recording_id="003", root=tmp_path)
    (tmp_path / "work").mkdir()
    result = step.run(recording, tmp_path / "work")
    (name,) = [name for name in result.artifacts if name.endswith(".json")]
    assert json.loads(result.artifacts[name].read_text(encoding="utf-8"))["format"] == TABLE
    # a BIDS recording whose JSON is missing is read as a table too, and says what it lacks
    bids = write_bids_physio(tmp_path / "beh")
    (bids.parent / "sub-01_task-play_run-1_recording-cardiac_physio.json").unlink()
    (tmp_path / "signals.csv").write_text(f"recording,person,stage,file\n003,child,raw,{bids.relative_to(tmp_path).as_posix()}\n", encoding="utf-8")
    with pytest.raises(UnreadableSignalError, match="since a BIDS recording needs its sub-01_task-play_run-1_recording-cardiac_physio.json"):
        step.run(recording, tmp_path / "work")
