from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from macaw.analysis.run import analyze
from macaw.config.loader import resolve_config, scaffold_project_config
from macaw.extractors.prep import PREP_INFO_NAME, MediaPrepExtractor, PrepInfo
from macaw.project.layout import layout_for
from macaw.store.longtable import build_long_rows, concat_long_tables, write_long_table
from macaw.store.schema import Scale

RATE = 10
DURATION = 60.0
TIMES = np.round(np.arange(0, DURATION, 1 / RATE), 3)
RECORDINGS = ("f1_play", "f2_play", "f3_play", "f4_play", "f1_clean")


@pytest.fixture
def families(tmp_path):
    for rid in RECORDINGS:
        raw = tmp_path / "raw" / rid
        raw.mkdir(parents=True)
        for who in ("parent", "child"):
            (raw / f"{rid}_{who}.wav").write_bytes(b"")
    path = tmp_path / "project.yaml"
    scaffold_project_config(path, name="demo", raw_dir=tmp_path / "raw", output_dir=tmp_path / "out", roles=("parent", "child"))
    text = path.read_text(encoding="utf-8").replace('recording_pattern: "{group_id}"', 'recording_pattern: "{group_id}_{task}"')
    path.write_text(text, encoding="utf-8")
    layout = layout_for(resolve_config(path))
    rng = np.random.default_rng(7)
    series = {}
    for rid in RECORDINGS:
        folder = layout.artifacts_dir(rid, MediaPrepExtractor.name)
        folder.mkdir(parents=True, exist_ok=True)
        prep = PrepInfo(recording_id=rid, t_origin_s=0.0, duration_s=DURATION, sample_rate=16000)
        (folder / PREP_INFO_NAME).write_text(json.dumps(prep.to_dict()), encoding="utf-8")
        parent = np.convolve(rng.normal(size=len(TIMES)), np.ones(5) / 5, mode="same")
        # the child of the first family follows the parent 1 s later
        child = np.roll(parent, RATE) + 0.3 * rng.normal(size=len(TIMES)) if rid == "f1_play" else np.convolve(rng.normal(size=len(TIMES)), np.ones(5) / 5, mode="same")
        series[rid] = (parent, child)
        write_frames(layout, rid, {"parent": parent, "child": child})

    def settings(text: str) -> None:
        path.write_text(path.read_text(encoding="utf-8") + text, encoding="utf-8")

    return SimpleNamespace(path=path, layout=layout, settings=settings, series=series)


def write_frames(layout, rid: str, by_person: dict, times=TIMES) -> None:
    rows = [
        build_long_rows(
            recording_id=rid, source="motion.mea", scale=Scale.FRAME, subject_id=who, camera="room",
            values=pd.DataFrame({"t_start": times, "t_end": times + 1 / RATE, "motion_energy": values}),
        )
        for who, values in by_person.items()
    ]
    write_long_table(concat_long_tables(rows), layout.long_table_path(rid))


def rmea_mean_abs_z(a: np.ndarray, b: np.ndarray, win: int, lag: int) -> np.ndarray:
    """Each window's mean over lags of |Fisher z|, every piece standardised on its own, as rMEA's MEAccf defines it."""
    n = (len(a) - win - lag) // win + 1
    out = []
    for w in range(n):
        s = w * win
        values = []
        for l in range(-lag, lag + 1):
            x = a[s + max(0, -l): s + max(0, -l) + win]
            y = b[s + max(0, l): s + max(0, l) + win]
            r = np.mean((x - x.mean()) / x.std() * (y - y.mean()) / y.std())
            values.append(abs(np.arctanh(r)))
        out.append(np.mean(values))
    return np.array(out)


def synchrony_entry(project, **settings) -> None:
    given = "".join(f"\n    {key}: {value}" for key, value in settings.items())
    project.settings(f"analysis:\n  - name: sync\n    method: synchrony\n    series: motion_energy\n    window_s: 10\n    max_lag_s: 2\n    smooth_s: 0{given}\n")


def test_synchrony_is_rmea_s_windowed_lagged_cross_correlation_and_finds_who_follows(families):
    synchrony_entry(families)
    outcome = analyze(families.path)[0]
    assert not outcome.failed
    table = pd.read_csv(outcome.table).set_index("recording_id")
    parent, child = families.series["f2_play"]
    expected = rmea_mean_abs_z(parent, child, 10 * RATE, 2 * RATE)
    row = table.loc["f2_play"]
    assert (row["subject_id"], row["subject_id_b"]) == ("parent", "child")
    assert row["windows"] == len(expected) == 5 and row["mean_z"] == pytest.approx(expected.mean(), abs=1e-9)
    coupled = table.loc["f1_play"]
    assert coupled["peak_lag_s"] == pytest.approx(1.0) and coupled["peak_z"] > 1.0
    # pseudo pairs: a parent of one other family with a child of another, in the same task
    assert coupled["pseudo_pairs"] == 6 and coupled["mean_z_pseudo_p"] == pytest.approx(1 / 7)
    assert coupled["peak_z_shuffled_p"] < 0.05 and coupled["shuffles"] == 44
    # no other family was recorded cleaning up
    assert table.loc["f1_clean", "pseudo_pairs"] == 0 and np.isnan(table.loc["f1_clean", "mean_z_pseudo_p"])
    meaning = pd.read_csv(families.layout.analysis_dir / "sync_dictionary.csv").set_index("column")
    assert "no timing in common" in meaning.loc["mean_z_shuffled_p", "meaning"] and meaning.loc["peak_lag_s", "unit"] == "s"


def test_synchrony_leaves_out_windows_a_series_mostly_lacks_and_counts_the_rest(families):
    parent, child = families.series["f2_play"]
    # the child is not seen for 15 s: the second window and half the third
    seen = (TIMES < 10) | (TIMES >= 25)
    rows = [
        build_long_rows(recording_id="f2_play", source="motion.mea", scale=Scale.FRAME, subject_id="parent", camera="room",
                        values=pd.DataFrame({"t_start": TIMES, "t_end": TIMES + 0.1, "motion_energy": parent})),
        build_long_rows(recording_id="f2_play", source="motion.mea", scale=Scale.FRAME, subject_id="child", camera="room",
                        values=pd.DataFrame({"t_start": TIMES[seen], "t_end": TIMES[seen] + 0.1, "motion_energy": child[seen]})),
    ]
    write_long_table(concat_long_tables(rows), families.layout.long_table_path("f2_play"))
    synchrony_entry(families)
    table = pd.read_csv(analyze(families.path)[0].table).set_index("recording_id")
    assert table.loc["f2_play", "windows"] == 3


def test_synchrony_says_so_where_the_recording_has_no_such_measure(families):
    project = families
    project.settings("analysis:\n  - name: sync\n    method: synchrony\n    series: upper_body_speed\n")
    outcome = analyze(project.path)[0]
    assert len(outcome.failed) == len(RECORDINGS)
    assert "series upper_body_speed: the recording has no frames of a measure of that name" in outcome.failed[0]["error"]


def test_the_methods_describe_a_built_in_with_its_settings_and_cite_the_method():
    from macaw.qc.boilerplate import _analysis, load_references, render

    text = _analysis({"name": "sync", "method": "synchrony", "settings": {"series": "upper_body_speed"}, "recordings": 12, "segmented": False})
    assert "windows of 30 s" in text and "up to 3 s in either direction" in text and "a function written for this study" not in text
    rendered, used = render({"Analyses": [text]}, load_references())
    assert {"boker2002", "kleinbub2021", "ramseyer2011", "bernieri1988"} <= set(used)
    assert "(Boker et al., 2002" in rendered or "(Boker, Rotondo" in rendered
