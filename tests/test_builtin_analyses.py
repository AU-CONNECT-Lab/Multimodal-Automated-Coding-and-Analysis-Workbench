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


def test_pseudo_pairs_are_averaged_over_the_pair_s_own_windows():
    from macaw.analysis.builtin import synchrony as sync

    rng = np.random.default_rng(3)
    a, b = rng.normal(size=600), rng.normal(size=600)
    grid = sync.Grid(100, 20, 10.0, 0.0, 0.8)
    # the pair kept only its first and third windows
    null = sync._pseudo_null({"r3": ("f3", a)}, {"r4": ("f4", b)}, grid, 10, np.random.default_rng(0), np.array([0, 200]))
    assert null["mean_z"] == pytest.approx([rmea_mean_abs_z(a, b, 100, 20)[[0, 2]].mean()], abs=1e-9)


def test_shuffles_are_drawn_for_a_pair_with_many_windows():
    from macaw.analysis.builtin.common import derangements

    assert derangements(200, 5, np.random.default_rng(0)).shape == (5, 200)
    assert derangements(4, 1000, np.random.default_rng(0)).shape == (9, 4)


def test_synchrony_stops_where_rate_hz_is_above_the_measure_s_frame_rate(families):
    parent, child = families.series["f2_play"]
    every = slice(None, None, 2)
    write_frames(families.layout, "f2_play", {"parent": parent[every], "child": child[every]}, times=TIMES[every])
    synchrony_entry(families)
    outcome = analyze(families.path)[0]
    assert [failure["recording_id"] for failure in outcome.failed] == ["f2_play"]
    assert "frame about every 0.2 s" in outcome.failed[0]["error"] and "set rate_hz to at most 5" in outcome.failed[0]["error"]


def test_synchrony_says_so_where_the_recording_has_no_such_measure(families):
    project = families
    project.settings("analysis:\n  - name: sync\n    method: synchrony\n    series: upper_body_speed\n")
    outcome = analyze(project.path)[0]
    assert len(outcome.failed) == len(RECORDINGS)
    assert "series upper_body_speed: the recording has no frames of a measure of that name" in outcome.failed[0]["error"]


def test_synchrony_gives_empty_rows_for_a_segment_where_nothing_was_observed(families):
    (families.path.parent / "segments.csv").write_text("recording,segment,start_s,end_s\nf2_play,late,70,80\n", encoding="utf-8")
    synchrony_entry(families)
    outcome = analyze(families.path)[0]
    assert not outcome.failed
    table = pd.read_csv(outcome.table)
    late = table[table["segment"] == "late"]
    assert len(late) == 1 and late["windows"].iloc[0] == 0 and np.isnan(late["mean_z"].iloc[0])


def test_the_methods_describe_a_built_in_with_its_settings_and_cite_the_method():
    from macaw.qc.boilerplate import _analysis, load_references, render

    text = _analysis({"name": "sync", "method": "synchrony", "settings": {"series": "upper_body_speed"}, "recordings": 12, "segmented": False})
    assert "windows of 30 s" in text and "up to 3 s in either direction" in text and "a function written for this study" not in text
    rendered, used = render({"Analyses": [text]}, load_references())
    assert {"boker2002", "kleinbub2021", "ramseyer2011", "bernieri1988"} <= set(used)
    assert "(Boker et al., 2002" in rendered or "(Boker, Rotondo" in rendered


class Fake:
    """Enough of an analysis's data for the built-ins that read events, pairs or sequences."""

    def __init__(self, talk=None, codes=None, features=None, sequence=None, people=("parent", "child"), start_s=0.0, end_s=100.0, cuts=()):
        self.people, self.start_s, self.end_s, self.cuts = list(people), start_s, end_s, list(cuts)
        self._talk, self._codes, self._features, self._sequence = talk, codes, features, sequence
        self.described = {}

    def table(self, name):
        assert name == "talk"
        return self._talk

    def codes(self, tier=None, annotator=None):
        found = self._codes[self._codes["tier"] == tier]
        return found if annotator is None else found[found["annotator"] == annotator]

    def features(self, names=None, scale=None):
        return self._features

    def sequence(self, of, step_s, tier=None, annotator=None):
        return self._sequence

    def describe(self, column, meaning, unit=None):
        self.described[column] = (meaning, unit)


def talk(rows):
    return pd.DataFrame(rows, columns=["subject_id", "t_start", "t_end"]).assign(kept=True)


def test_an_answer_starts_within_the_window_before_the_bidder_speaks_again_and_outlasts_the_bid():
    from macaw.analysis.builtin.responses import responses

    data = Fake(talk([
        ("child", 0, 2), ("parent", 3, 4),            # answered 1 s after
        ("child", 10, 12), ("parent", 11, 13),         # answered by overlapping talk, -1 s
        ("child", 20, 25), ("parent", 21, 22),         # a backchannel inside the bid is no answer
        ("child", 30, 31), ("child", 32, 33), ("parent", 34, 35),  # the child spoke again first: only the second is answered
        ("child", 50, 51),                             # nothing for 5 s
        ("child", 60, 61), ("parent", 70, 71),         # too late
        ("child", 97, 98),                             # its window runs past the end
    ]), cuts=[(80, 90)])
    table = responses(data).set_index(["subject_id", "subject_id_b"])
    row = table.loc[("parent", "child")]
    assert (row["bids"], row["unobserved"], row["responded"]) == (7, 1, 3)
    assert row["rate"] == pytest.approx(3 / 7) and row["latency_median_s"] == pytest.approx(1.0)
    assert row["latency_mean_s"] == pytest.approx((1 - 1 + 1) / 3)
    # the parent's talk before the cut cannot be followed through it
    cut = Fake(talk([("parent", 76, 77)]), cuts=[(80, 90)])
    assert responses(cut).set_index("subject_id").loc["child", "unobserved"] == 1
    # a window not watched whole is left out answered or not, so the rate is not of the answered ones only
    for near in ([("child", 96, 97), ("parent", 98, 99)], [("parent", 76, 77), ("child", 78, 79)]):
        rows = responses(Fake(talk(near), cuts=[(80, 90)])).set_index("subject_id_b")
        bidder = near[0][0]
        assert (rows.loc[bidder, "bids"], rows.loc[bidder, "unobserved"], rows.loc[bidder, "responded"]) == (0, 1, 0)


def test_a_code_without_length_is_answered_like_any_other():
    from macaw.analysis.builtin.responses import responses

    codes = pd.DataFrame(
        [("child", "bids", 10, 10, "points"), ("parent", "bids", 11, 12, "names")], columns=["subject_id", "tier", "t_start", "t_end", "label"],
    ).assign(annotator="ann", abstained=False)
    row = responses(Fake(codes=codes), of="codes", tier="bids").set_index("subject_id").loc["parent"]
    assert (row["bids"], row["responded"], row["latency_median_s"]) == (1, 1, 1.0)


def test_responses_read_one_coder_s_codes_of_a_tier():
    from macaw.analysis.builtin.responses import responses

    codes = pd.DataFrame(
        [("child", "bids", 0, 1, "points", "ann"), ("parent", "bids", 2, 3, "names", "ann"), ("parent", "bids", 2, 3, "names", "other")],
        columns=["subject_id", "tier", "t_start", "t_end", "label", "annotator"],
    ).assign(abstained=False)
    with pytest.raises(Exception, match="give annotator"):
        responses(Fake(codes=codes), of="codes", tier="bids")
    table = responses(Fake(codes=codes), of="codes", tier="bids", annotator="ann").set_index("subject_id")
    assert table.loc["parent", "responded"] == 1 and table.loc["parent", "latency_median_s"] == pytest.approx(1.0)


def test_convergence_compares_adjacent_turns_with_the_others_and_follows_them_over_time():
    from macaw.analysis.builtin.convergence import convergence, entrainment

    pairs = pd.DataFrame({"t_start": [1.0, 2.0, 3.0, 4.0], "x": [100.0, 200.0, 300.0, 400.0], "y": [110.0, 190.0, 305.0, 401.0]})
    found = entrainment(pairs)
    every = np.abs(pairs["y"].to_numpy()[:, None] - pairs["x"].to_numpy()[None, :])
    assert found["adjacent_diff"] == pytest.approx(np.mean([10, 10, 5, 1]))
    assert found["nonadjacent_diff"] == pytest.approx((every.sum() - np.trace(every)) / 12)
    assert found["proximity"] > 0 and found["convergence_r"] > 0.9 and found["synchrony_r"] > 0.99
    features = pd.DataFrame({
        "subject_id": ["child"] * 4, "subject_id_b": ["parent"] * 4, "t_start": pairs["t_start"],
        "prior_turn_f0_mean_hz": pairs["x"], "next_turn_f0_mean_hz": pairs["y"],
        "prior_turn_intensity_db": [60.0, 62.0, 64.0, 66.0], "next_turn_intensity_db": [50.0, 52.0, 54.0, 56.0],
    })
    table = convergence(Fake(features=features), measures=["turn_f0_mean_hz", "turn_intensity_db"]).set_index(["subject_id", "measure"])
    assert table.loc[("child", "turn_f0_mean_hz"), "adjacent_diff"] == pytest.approx(6.5)
    # intensity depends on the microphone: each speaker's own scale, so the 10 dB between the microphones is gone
    loud = table.loc[("child", "turn_intensity_db")]
    assert bool(loud["standardised"]) and loud["adjacent_diff"] == pytest.approx(0.0)
    assert table.loc[("parent", "turn_f0_mean_hz"), "pairs"] == 0
    with pytest.raises(Exception, match="not among the turn measures"):
        convergence(Fake(features=features), measures=["loudness"])


def test_lag_sequences_count_what_follows_with_pauses_and_never_across_a_cut():
    from macaw.analysis.builtin.sequences import lag_sequences

    data = Fake(talk([("child", 0, 1), ("parent", 1.5, 2), ("child", 2.5, 3), ("parent", 6, 7), ("child", 7.5, 8), ("parent", 95, 96)]), cuts=[(20, 30)])
    table = lag_sequences(data).set_index(["given", "target"])
    # child parent child pause parent child | cut | parent
    assert table.loc[("child", "parent"), "count"] == 1 and table.loc[("parent", "child"), "count"] == 2
    assert table.loc[("child", "pause"), "count"] == 1 and table.loc[("pause", "parent"), "count"] == 1
    assert table["transitions"].iloc[0] == 5 and table.loc[("parent", "child"), "probability"] == pytest.approx(1.0)
    assert table.loc[("parent", "child"), "yules_q"] == pytest.approx(1.0)
    plain = lag_sequences(data, pause_s=None).set_index(["given", "target"])
    assert plain.loc[("child", "parent"), "count"] == 2
    # without a pause nothing is ruled out, and the residual is the adjusted residual of the independence model
    n_g, n_t, n = 2, 2, 4
    expected = n_g * n_t / n
    assert plain.loc[("child", "parent"), "expected"] == pytest.approx(expected)
    assert plain.loc[("child", "parent"), "adjusted_residual"] == pytest.approx((2 - expected) / np.sqrt(expected * (1 - n_g / n) * (1 - n_t / n)))


def test_talk_running_into_a_cut_is_left_out_but_still_keeps_a_pause_from_being_read_while_it_lasts():
    from macaw.analysis.builtin.sequences import lag_sequences

    # the parent talks from 8 s into the cut at 20 s, while the child speaks twice
    data = Fake(talk([("child", 5, 7), ("parent", 8, 25), ("child", 12, 13), ("parent", 40, 41)]), cuts=[(20, 30)])
    table = lag_sequences(data)
    assert "pause" not in set(table["given"]) and table.set_index(["given", "target"]).loc[("child", "child"), "count"] == table["count"].sum() == 1


def test_a_pause_never_follows_a_pause_so_that_cell_is_ruled_out_of_the_expected_counts():
    from macaw.analysis.builtin.sequences import PAUSE, lag_table

    labels = "A B pause A A B pause B A pause A B B A pause B B A A pause A B A B pause A A".split()
    table = lag_table(labels, [0] * len(labels), 1).set_index(["given", "target"])
    # the fitted counts and standardized Pearson residuals of the Poisson model of rows and columns without that cell
    assert table.loc[(PAUSE, PAUSE), "expected"] == 0 and np.isnan(table.loc[(PAUSE, PAUSE), "adjusted_residual"])
    assert table.loc[(PAUSE, "A"), "expected"] == pytest.approx(3.3) and table.loc[("A", "A"), "expected"] == pytest.approx(4.235)
    assert table.loc[(PAUSE, "A"), "adjusted_residual"] == pytest.approx(0.6865714, abs=1e-6)
    assert table.loc[("A", "B"), "adjusted_residual"] == pytest.approx(1.3054806, abs=1e-6)
    assert table.groupby(level="given")["expected"].sum().to_dict() == pytest.approx(table.groupby(level="given")["count"].sum().to_dict())
    # at lag 2 a pause may follow a pause
    assert lag_table(labels, [0] * len(labels), 2).set_index(["given", "target"]).loc[(PAUSE, PAUSE), "expected"] > 0
    from macaw.qc.boilerplate import _analysis

    said = {lag: _analysis({"name": "seq", "method": "lag_sequences", "settings": {"lag": lag}, "recordings": 3, "segmented": False}) for lag in (1, 2)}
    assert "fitted with that cell ruled out" in said[1] and "ruled out" not in said[2]


def test_state_transitions_of_codes_name_each_participant_and_read_one_coder():
    from macaw.analysis.builtin.sequences import state_transitions
    from macaw.store.sequence import to_state_sequence

    codes = pd.DataFrame(
        [("child", "affect", "ann", 0.0, 1.0, "pos"), ("child", "affect", "model", 0.0, 2.0, "neg")],
        columns=["subject_id", "tier", "annotator", "t_start", "t_end", "label"],
    ).assign(abstained=False)

    class Coded(Fake):
        def sequence(self, of, step_s, tier=None, annotator=None):
            return to_state_sequence(self.codes(tier, annotator).assign(recording_id="r"), step_s=step_s, t_start=self.start_s, t_end=self.end_s, cuts=self.cuts)

    with pytest.raises(Exception, match="give annotator"):
        state_transitions(Coded(codes=codes, end_s=2.0), of="codes", tier="affect")
    # the parent was never coded here: still a participant, in state none, under the same names as anywhere else
    table = state_transitions(Coded(codes=codes, end_s=2.0), of="codes", tier="affect", annotator="ann").set_index(["from_state", "to_state"])
    assert table.loc[("child=pos; parent=none", "child=none; parent=none"), "count"] == 1
    assert table["count"].sum() == 3


def test_state_transitions_count_joint_states_step_to_step():
    from macaw.analysis.builtin.sequences import state_transitions

    t = np.arange(6) * 0.5
    sequence = pd.concat([
        pd.DataFrame({"series": "parent", "t": t, "state": ["speech", "speech", "none", "none", None, "none"]}),
        pd.DataFrame({"series": "child", "t": t, "state": ["none", "none", "speech", "speech", "none", "none"]}),
    ])
    table = state_transitions(Fake(sequence=sequence)).set_index(["from_state", "to_state"])
    talking, answering = "child=none; parent=speech", "child=speech; parent=none"
    assert table.loc[(talking, talking), "count"] == 1 and table.loc[(talking, answering), "count"] == 1
    # the step without a state breaks the chain
    assert table["count"].sum() == 3 and table.loc[(answering, answering), "probability"] == pytest.approx(1.0)
