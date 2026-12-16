"""Acoustic-prosodic entrainment between the turns on either side of each change of speaker: proximity, convergence and
synchrony, for each direction and voice measure."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from macaw.analysis.builtin import Builtin
from macaw.exceptions import MacawError

CONDITION = (
    "Rests on prosody.turn_pairs, so on the voice measures of whole turns; a measure that depends on the microphone is "
    "standardised within each speaker first, and its differences are in that speaker's standard deviations."
)


def convergence(data, measures: list[str] | None = None):
    from macaw.extractors.audio.prosody.turn_pairs import PAIRED

    names = list(PAIRED) if measures is None else list(measures)
    unknown = sorted(set(names) - set(PAIRED))
    if unknown:
        raise MacawError(f"measures {', '.join(unknown)} are not among the turn measures prosody.turn_pairs pairs: {', '.join(PAIRED)}")
    pairs = data.features([f"{side}_{name}" for name in names for side in ("prior", "next")], scale="event")
    rows = []
    for name in names:
        prior, after = f"prior_{name}", f"next_{name}"
        if pairs.empty or prior not in pairs.columns or after not in pairs.columns:
            continue
        found = pairs[["subject_id", "subject_id_b", "t_start", prior, after]].rename(columns={prior: "x", after: "y"})
        found = found.astype({"subject_id": str, "subject_id_b": str}).dropna(subset=["x", "y"])
        standardised = not PAIRED[name][2]
        if standardised:
            found = _within_speaker(found)
        for taker, giver in itertools.permutations(data.people, 2):
            mine = found[(found["subject_id"] == taker) & (found["subject_id_b"] == giver)].sort_values("t_start")
            rows.append({"subject_id": taker, "subject_id_b": giver, "measure": name, "standardised": standardised, **entrainment(mine)})
    _describe(data)
    return pd.DataFrame(rows) if rows else None


def entrainment(pairs: pd.DataFrame) -> dict:
    """pairs: x the earlier speaker's turn, y the new speaker's, t_start the change, one row per change in time order."""
    x, y, t = (pairs[column].to_numpy(dtype=float) for column in ("x", "y", "t_start"))
    n = len(x)
    out = {"pairs": n, "adjacent_diff": np.nan, "nonadjacent_diff": np.nan, "proximity": np.nan, "convergence_r": np.nan, "synchrony_r": np.nan}
    if n == 0:
        return out
    adjacent = np.abs(y - x)
    out["adjacent_diff"] = float(adjacent.mean())
    if n >= 2:
        every = np.abs(y[:, None] - x[None, :])
        out["nonadjacent_diff"] = float((every.sum() - np.trace(every)) / (n * (n - 1)))
        out["proximity"] = out["nonadjacent_diff"] - out["adjacent_diff"]
    if n >= 3:
        out["convergence_r"] = _pearson(t, -adjacent)
        out["synchrony_r"] = _pearson(x, y)
    return out


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def _within_speaker(found: pd.DataFrame) -> pd.DataFrame:
    """Each speaker's values over their mean and standard deviation, across the turns they handed over and took."""
    pooled = pd.concat([
        found[["subject_id_b", "x"]].set_axis(["who", "value"], axis=1),
        found[["subject_id", "y"]].set_axis(["who", "value"], axis=1),
    ])
    mean, sd = pooled.groupby("who")["value"].mean(), pooled.groupby("who")["value"].std(ddof=0)
    sd = sd.where(sd > 0)
    return found.assign(
        x=(found["x"] - found["subject_id_b"].map(mean)) / found["subject_id_b"].map(sd),
        y=(found["y"] - found["subject_id"].map(mean)) / found["subject_id"].map(sd),
    ).dropna(subset=["x", "y"])


def _describe(data) -> None:
    data.describe("measure", "The voice measure of the turns, as prosody.turn_pairs gives it without its prior_ or next_.")
    data.describe("standardised", "True where the measure depends on the microphone and was standardised within each speaker first.")
    data.describe("pairs", "Changes of speaker from subject_id_b to subject_id at which both turns have the measure.", "count")
    data.describe("adjacent_diff", f"Mean absolute difference between subject_id's turn and subject_id_b's turn just before it. {CONDITION}")
    data.describe("nonadjacent_diff", "Mean absolute difference between subject_id's turn and each of subject_id_b's turns before other changes of speaker.")
    data.describe("proximity", "nonadjacent_diff less adjacent_diff: positive where subject_id's turn lies closer to the turn it answers than to subject_id_b's other turns.")
    data.describe("convergence_r", "Pearson correlation of the adjacent difference, negated, with time: positive where the two turns grow closer over the span.")
    data.describe("synchrony_r", "Pearson correlation between subject_id_b's turn and subject_id's turn after it, across the changes of speaker.")


def _methods(settings: dict) -> str:
    measures = "each voice measure of the turns" if settings.get("measures") is None else f"the turn measures {', '.join(settings['measures'])}"
    return (
        f"Acoustic-prosodic entrainment was computed for {measures} from the turns on either side of each change of speaker, "
        "for each two participants and each direction, as proximity, convergence and synchrony [levitan2011]: proximity as "
        "the mean absolute difference between the new speaker's turn and the previous speaker's turns before other changes, "
        "less that between the two adjacent turns; convergence as the Pearson correlation of the adjacent difference, "
        "negated, with time; and synchrony as the Pearson correlation of the two adjacent turns' values. Measures that "
        "depend on the microphone (intensity, shimmer, harmonics-to-noise ratio and cepstral peak prominence) were "
        "standardised within each speaker first."
    )


BUILTIN = Builtin(convergence, _methods)
