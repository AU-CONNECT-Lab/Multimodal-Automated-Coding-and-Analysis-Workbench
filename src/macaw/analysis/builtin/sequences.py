"""What follows what: lag sequential analysis of events, and transitions between joint states on a time grid."""

from __future__ import annotations

import numpy as np
import pandas as pd

from macaw.analysis.builtin import Builtin
from macaw.analysis.builtin.common import events, runs_between_cuts
from macaw.exceptions import MacawError

PAUSE = "pause"


def lag_sequences(data, of: str = "speech", tier: str | None = None, annotator: str | None = None, lag: int = 1, pause_s: float | None = 2.0):
    if int(lag) != lag or lag < 1:
        raise MacawError(f"lag {lag} has to be a whole number of events, 1 or more")
    if pause_s is not None and pause_s <= 0:
        raise MacawError(f"pause_s {pause_s:g} has to be above 0, or null for no pauses")
    found = events(data, of, tier, annotator)
    labels, runs = with_pauses(found, pause_s, runs_between_cuts(data, found["t_start"].to_numpy(dtype=float)))
    _describe_lags(data, of, pause_s)
    return lag_table(labels, runs, int(lag))


def with_pauses(found: pd.DataFrame, pause_s: float | None, runs: np.ndarray) -> tuple[list[str], list[int]]:
    """The events' labels in time order, a pause before each event that follows pause_s or more with nothing going on,
    and each one's uncut stretch of the span."""
    labels, where = [], []
    busy_until, run_of = -np.inf, None
    for label, start, end, run in zip(found["label"], found["t_start"], found["t_end"], runs):
        if pause_s is not None and run == run_of and start - busy_until >= pause_s:
            labels.append(PAUSE)
            where.append(run)
        if run != run_of:
            busy_until = -np.inf
        labels.append(str(label))
        where.append(int(run))
        busy_until, run_of = max(busy_until, float(end)), run
    return labels, where


def lag_table(labels: list[str], runs: list[int], lag: int) -> pd.DataFrame:
    """For each given and target event, how often the target came lag events after the given one within an uncut stretch,
    with the conditional probability, the adjusted residual and Yule's Q of the 2 x 2 table."""
    pairs = [(labels[i], labels[i + lag]) for i in range(len(labels) - lag) if runs[i] == runs[i + lag]]
    columns = ["given", "target", "lag", "count", "given_count", "target_count", "transitions", "probability", "expected", "adjusted_residual", "yules_q"]
    if not pairs:
        return pd.DataFrame(columns=columns)
    names = sorted(set(labels))
    counts = pd.crosstab(pd.Series([g for g, _ in pairs], name="given"), pd.Series([t for _, t in pairs], name="target")).reindex(index=names, columns=names, fill_value=0)
    table = counts.to_numpy(dtype=float)
    total = table.sum()
    given, target = table.sum(axis=1, keepdims=True), table.sum(axis=0, keepdims=True)
    expected = given * target / total
    with np.errstate(invalid="ignore", divide="ignore"):
        probability = np.where(given > 0, table / given, np.nan)
        residual = (table - expected) / np.sqrt(expected * (1 - given / total) * (1 - target / total))
        a, b, c = table, given - table, target - table
        d = total - given - target + table
        q = (a * d - b * c) / (a * d + b * c)
    grid = np.meshgrid(np.arange(len(names)), np.arange(len(names)), indexing="ij")
    return pd.DataFrame({
        "given": [names[i] for i in grid[0].ravel()], "target": [names[j] for j in grid[1].ravel()], "lag": lag,
        "count": table.ravel().astype(int), "given_count": np.broadcast_to(given, table.shape).ravel().astype(int),
        "target_count": np.broadcast_to(target, table.shape).ravel().astype(int), "transitions": int(total),
        "probability": probability.ravel(), "expected": expected.ravel(), "adjusted_residual": residual.ravel(), "yules_q": q.ravel(),
    })


def state_transitions(data, of: str = "speech", step_s: float = 0.5, tier: str | None = None, annotator: str | None = None):
    if of == "codes" and tier is None:
        raise MacawError("of codes needs a tier: the tier whose codes make the states")
    sequence = data.sequence(of, step_s, tier, annotator)
    _describe_states(data, of, step_s)
    return transition_table(sequence, step_s)


def transition_table(sequence: pd.DataFrame, step_s: float) -> pd.DataFrame:
    """How often each joint state, every series' state at once, gave way to each in the next step, and the share of the
    steps out of a state that went to each; a step without a state in some series breaks the chain."""
    columns = ["from_state", "to_state", "count", "probability"]
    if sequence.empty:
        return pd.DataFrame(columns=columns)
    wide = sequence.pivot_table(index="t", columns="series", values="state", aggfunc="first", dropna=False).sort_index()
    wide = wide.reindex(columns=sorted(wide.columns, key=str))
    known = wide.notna().all(axis=1).to_numpy()
    joint = ["; ".join(f"{series}={state}" for series, state in zip(wide.columns, row)) if ok else None for row, ok in zip(wide.itertuples(index=False), known)]
    t = wide.index.to_numpy(dtype=float)
    follows = np.isclose(np.diff(t), step_s) & known[:-1] & known[1:]
    pairs = pd.DataFrame({"from_state": [joint[i] for i in np.flatnonzero(follows)], "to_state": [joint[i + 1] for i in np.flatnonzero(follows)]})
    if pairs.empty:
        return pd.DataFrame(columns=columns)
    counts = pairs.value_counts().rename("count").reset_index()
    counts["probability"] = counts["count"] / counts.groupby("from_state")["count"].transform("sum")
    return counts.sort_values(["from_state", "to_state"]).reset_index(drop=True)[columns]


def _describe_lags(data, of: str, pause_s: float | None) -> None:
    kind = "a person's stretch of talk, named by the person" if of == "speech" else "a coded interval, named by its person and code"
    pause = f", or {PAUSE}: {pause_s:g} s or more in which nothing went on" if pause_s is not None else ""
    data.describe("given", f"The earlier event: {kind}{pause}.")
    data.describe("target", "The later event, lag events after the given one; events are in the order they start, and none is read as following across a stretch cut out.")
    data.describe("lag", "Events from the given one to the target.", "count")
    data.describe("count", "Times the target came lag events after the given one.", "count")
    data.describe("given_count", "Transitions starting from the given event.", "count")
    data.describe("target_count", "Transitions ending in the target.", "count")
    data.describe("transitions", "All transitions of the span at this lag.", "count")
    data.describe("probability", "count over given_count: the probability of the target lag events after the given one.")
    data.describe("expected", "given_count times target_count over transitions: the count were the two unrelated.", "count")
    data.describe("adjusted_residual", "count less expected over its standard error, read as a z score: above 1.96 the target follows the given event more often than chance at p < .05.")
    data.describe("yules_q", "Yule's Q of the 2 x 2 table of given or not against target or not, from -1 to 1; 0 where the two are unrelated.")


def _describe_states(data, of: str, step_s: float) -> None:
    what = {"speech": "each person speaking or none", "floor": "whose turn it is, or overlap", "codes": "each person's code"}[of]
    data.describe("from_state", f"The joint state of a {step_s:g} s step: {what}, every series at once.")
    data.describe("to_state", "The joint state of the step after it.")
    data.describe("count", "Steps in from_state followed by a step in to_state; staying in one state counts too.", "count")
    data.describe("probability", f"count over all steps out of from_state. Depends on the step: the shorter it is, the more often a state follows itself.")


def _lag_methods(settings: dict) -> str:
    what = "each participant's stretches of talk" if settings["of"] == "speech" else f"the intervals coded in tier {settings['tier']}"
    pause = (
        f", with a pause inserted wherever nothing went on for {settings['pause_s']:g} s or more" if settings.get("pause_s") is not None else ""
    )
    return (
        f"A lag sequential analysis [bakeman2011] was run on {what}, in the order they started{pause}, no sequence crossing a "
        f"stretch cut out: for each two kinds of event, the count of the second coming {settings['lag']} event"
        f"{'' if settings['lag'] == 1 else 's'} after the first, its conditional probability, its adjusted residual and Yule's Q."
    )


def _state_methods(settings: dict) -> str:
    what = {"speech": "who was speaking", "floor": "whose turn it was", "codes": f"each participant's code in tier {settings.get('tier')}"}[settings["of"]]
    return (
        f"The joint state of the participants, {what}, was read in steps of {settings['step_s']:g} s, and the count and "
        "probability of each state giving way to each in the next step were computed, staying in a state included."
    )


LAG_SEQUENCES = Builtin(lag_sequences, _lag_methods)
STATE_TRANSITIONS = Builtin(state_transitions, _state_methods)
