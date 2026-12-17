"""Pieces the built-in analyses share."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from macaw.exceptions import MacawError

# controls are drawn the same way on every run, so a table is computed again only when what it reads changes
SEED = 0


def against(value: float, null: np.ndarray) -> tuple[float, float]:
    """(p, effect size) of a value against control values; p counts the value itself among them."""
    null = np.asarray(null, dtype=float)
    null = null[np.isfinite(null)]
    if not np.isfinite(value) or len(null) == 0:
        return np.nan, np.nan
    p = (1 + int(np.sum(null >= value))) / (1 + len(null))
    sd = null.std(ddof=1) if len(null) > 1 else 0.0
    return p, (value - null.mean()) / sd if sd > 0 else np.nan


def derangements(n: int, most: int, rng: np.random.Generator) -> np.ndarray:
    """Orders of n items that leave none in its place: all of them where there are at most `most`, else `most` drawn."""
    if n < 2 or most < 1:
        return np.empty((0, n), dtype=int)
    if derangement_count(n, most) <= most:
        return np.array([p for p in itertools.permutations(range(n)) if all(p[i] != i for i in range(n))], dtype=int).reshape(-1, n)
    found: list[np.ndarray] = []
    while len(found) < most:
        order = rng.permutation(n)
        if np.all(order != np.arange(n)):
            found.append(order)
    return np.array(found, dtype=int)


def derangement_count(n: int, above: int) -> int:
    """The number of orders of n items, n at least 1, that leave none in its place, counted only until it passes above."""
    previous, count = 1, 0
    for k in range(2, n + 1):
        previous, count = count, (k - 1) * (count + previous)
        if count > above:
            return count
    return count


def events(data, of: str, tier: str | None, annotator: str | None, touching: bool = False) -> pd.DataFrame:
    """Each stretch of talk or coded interval as subject_id, label, t_start, t_end in time order, those touching a cut left out or, with touching, marked in touches_cut."""
    if of == "speech":
        if tier is not None or annotator is not None:
            raise MacawError("tier and annotator choose among codes; leave them out where of is speech")
        talk = data.table("talk")
        if talk.empty:
            return pd.DataFrame(columns=["subject_id", "label", "t_start", "t_end"])
        talk = talk[talk["kept"].astype(bool)]
        found = talk.assign(label=talk["subject_id"].astype(str))
    elif of == "codes":
        if tier is None:
            raise MacawError("of codes needs a tier: the tier whose codes are the events")
        found = data.codes(tier, annotator)
        coders = sorted(found["annotator"].dropna().astype(str).unique())
        if len(coders) > 1:
            raise MacawError(f"tier {tier} has codes by {', '.join(coders)}; give annotator, the coder whose codes to read")
        found = found[~found["abstained"].astype(bool)] if "abstained" in found.columns else found
        found = found.assign(label=found["subject_id"].astype(str) + ": " + found["label"].astype(str))
    else:
        raise MacawError(f"of is speech or codes, not {of}")
    found = found[found["subject_id"].astype(str).isin(data.people)]
    found = found[["subject_id", "label", "t_start", "t_end"]].astype({"subject_id": str, "label": str, "t_start": float, "t_end": float})
    starts, ends = found["t_start"].to_numpy(), found["t_end"].to_numpy()
    touched = np.zeros(len(found), dtype=bool)
    for a, b in data.cuts:
        touched |= (starts < b) & (ends > a)
    found = found.assign(touches_cut=touched) if touching else found[~touched]
    return found.sort_values(["t_start", "t_end", "label"], kind="stable").reset_index(drop=True)


def runs_between_cuts(data, starts: np.ndarray) -> np.ndarray:
    """For each time, the number of the uncut stretch of the span it lies in, so nothing is read as following across a cut."""
    edges = sorted(b for a, b in data.cuts)
    return np.searchsorted(np.asarray(edges, dtype=float), starts, side="right")


def unobserved(data, start: float, end: float) -> bool:
    """Whether part of start to end lies outside the span or in a stretch cut out."""
    if start < data.start_s or end > data.end_s:
        return True
    return any(a < end and b > start for a, b in data.cuts)
