"""How often, and how soon, each person answers the other within a window after the other's talk or coded behaviour ends."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from macaw.analysis.builtin import Builtin
from macaw.analysis.builtin.common import events, unobserved
from macaw.exceptions import MacawError


def responses(data, window_s: float = 5.0, of: str = "speech", tier: str | None = None, annotator: str | None = None):
    if window_s <= 0:
        raise MacawError(f"window_s {window_s:g} has to be above 0")
    found = events(data, of, tier, annotator)
    rows = []
    for responder, bidder in itertools.permutations(data.people, 2):
        bids = found[found["subject_id"] == bidder]
        answers = found[found["subject_id"] == responder]
        latencies, censored = answered(bids, answers, window_s, data)
        answered_ = latencies[np.isfinite(latencies)]
        observed = int(len(bids) - censored)
        rows.append({
            "subject_id": responder, "subject_id_b": bidder, "bids": observed, "unobserved": int(censored),
            "responded": int(len(answered_)), "rate": len(answered_) / observed if observed else np.nan,
            "latency_median_s": float(np.median(answered_)) if len(answered_) else np.nan,
            "latency_mean_s": float(np.mean(answered_)) if len(answered_) else np.nan,
        })
    _describe(data, window_s, of, tier)
    return pd.DataFrame(rows) if rows else None


def answered(bids: pd.DataFrame, answers: pd.DataFrame, window_s: float, data) -> tuple[np.ndarray, int]:
    """For each bid that could be watched to its window's end, the latency of the answer (NaN where none came), and the
    number of bids that could not: an answer is the other's talk or behaviour starting before the bid's end plus the
    window and before the bidder starts again, and lasting past the bid's end."""
    starts, ends = bids["t_start"].to_numpy(dtype=float), bids["t_end"].to_numpy(dtype=float)
    their_starts, their_ends = answers["t_start"].to_numpy(dtype=float), answers["t_end"].to_numpy(dtype=float)
    order = np.argsort(starts, kind="stable")
    sorted_starts = starts[order]
    latencies, censored = [], 0
    for start, end in zip(starts, ends):
        again = sorted_starts[np.searchsorted(sorted_starts, end, side="left"):]
        limit = min(end + window_s, again[0] if len(again) else np.inf)
        hit = (their_starts >= start) & (their_starts <= limit) & (their_ends > end)
        if hit.any():
            latencies.append(float(their_starts[hit].min() - end))
        elif unobserved(data, end, limit):
            censored += 1
        else:
            latencies.append(np.nan)
    return np.asarray(latencies, dtype=float), censored


def _describe(data, window_s: float, of: str, tier: str | None) -> None:
    what = "stretches of talk" if of == "speech" else f"codes in tier {tier}"
    data.describe("bids", (
        f"subject_id_b's {what} after which the next {window_s:g} s could be watched whole (none of it cut out or past the span's end)."
    ), "count")
    data.describe("unobserved", f"subject_id_b's {what} whose next {window_s:g} s were partly cut out or past the span's end; left out of rate.", "count")
    data.describe("responded", f"Of the bids, those subject_id answered within {window_s:g} s: subject_id's {what} starting before the bid's end plus {window_s:g} s and before subject_id_b starts again, and lasting past the bid's end.", "count")
    data.describe("rate", "responded over bids.")
    data.describe("latency_median_s", "Median time from a bid's end to the start of its answer; negative where the answer started before the bid ended.", "s")
    data.describe("latency_mean_s", "Mean time from a bid's end to the start of its answer; negative where the answer started before the bid ended.", "s")


def _methods(settings: dict) -> str:
    if settings["of"] == "speech":
        what = "stretch of talk"
    else:
        coder = f" by {settings['annotator']}" if settings.get("annotator") else ""
        what = f"interval coded{coder} in tier {settings['tier']}"
    window = f"{settings['window_s']:g} s"
    return (
        f"For each two participants and each direction, each {what} of one counted as answered where the other's next "
        f"{what} started before its end plus {window}, and before the first spoke or acted again, and lasted past its end; "
        "an answer starting during it, such as an overlapping reply, counted, and one within it, such as a backchannel, did not. "
        f"The response rate was the share answered among those whose next {window} were observed whole, and the latency the "
        "time from its end to the answer's start."
    )


BUILTIN = Builtin(responses, _methods)
