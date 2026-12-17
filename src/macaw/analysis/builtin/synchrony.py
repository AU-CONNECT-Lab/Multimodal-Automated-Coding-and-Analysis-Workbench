"""Synchrony of two people's series of one frame measure, against shuffled windows and against pseudo pairs."""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd

from macaw.analysis.builtin import Builtin
from macaw.analysis.builtin.common import SEED, against, derangements
from macaw.exceptions import MacawError

STATISTICS = ("mean_z", "peak_z")
CONDITION = (
    "The series has to measure each person alone (motion energy only where each person's region shows that person and "
    "nothing else that moves). The shuffled control holds only where the task gives the two people no timing in common: "
    "on a task that starts or runs the same way for everyone, windows matched in time are alike for that reason alone, "
    "and pairs are found synchronous more often than chance allows. The pseudo-pair control needs recordings of the same "
    "task from other families."
)
# the condition in one sentence, for the pages and the command
SHORT = "Holds only where the series measures each person alone; the shuffled control only where the task gives the two people no timing in common."


def synchrony(
    data, series: str, window_s: float = 30.0, max_lag_s: float = 3.0, rate_hz: float = 10.0, smooth_s: float = 0.5,
    min_valid: float = 0.8, controls: int = 1000,
):
    if window_s <= 0 or max_lag_s < 0 or rate_hz <= 0 or smooth_s < 0 or not 0 < min_valid <= 1 or controls < 0:
        raise MacawError("window_s and rate_hz have to be above 0, max_lag_s, smooth_s and controls at least 0, and min_valid above 0 and at most 1")
    win, lag = int(round(window_s * rate_hz)), int(round(max_lag_s * rate_hz))
    if win < 3 or lag >= win:
        raise MacawError(f"a window of {window_s:g} s at {rate_hz:g} Hz holds {win} samples; it needs at least 3 and more than the {lag} of max_lag_s")
    grid = Grid(win, lag, rate_hz, smooth_s, min_valid)
    own = grid.series(data, series, check=True)
    # a named segment may lie where nothing was observed; the whole recording says whether the measure exists
    if not own and data.segment is None:
        raise MacawError(f"series {series}: the recording has no frames of a measure of that name")
    rng = np.random.default_rng(SEED)
    pool = _pseudo_pool(data, series, grid)
    rows = []
    for a, b in itertools.combinations(data.people, 2):
        row = {"subject_id": a, "subject_id_b": b}
        row.update(_pair(own.get(a), own.get(b), grid, controls, rng, pool.get(a, {}), pool.get(b, {})))
        rows.append(row)
    _describe(data, series, window_s, max_lag_s, min_valid)
    return pd.DataFrame(rows) if rows else None


class Grid:
    """How a frame measure becomes a series and the series windows."""

    def __init__(self, win: int, lag: int, rate_hz: float, smooth_s: float, min_valid: float):
        self.win, self.lag, self.rate_hz, self.min_valid = win, lag, rate_hz, min_valid
        self.smooth = max(1, int(round(smooth_s * rate_hz)))
        self.lags = np.arange(-lag, lag + 1)

    def series(self, data, name: str, check: bool = False) -> dict[str, np.ndarray]:
        """Each person's series on a 1/rate_hz grid from the span's start, smoothed over the samples present; a step without a frame stays empty."""
        frames = data.features([name], scale="frame")
        if frames.empty or name not in frames.columns:
            return {}
        if check:
            self._check_rate(frames, name)
        length = int(np.floor((data.end_s - data.start_s) * self.rate_hz))
        steps = np.floor((frames["t_start"].to_numpy(dtype=float) - data.start_s) * self.rate_hz).astype(int)
        values = pd.to_numeric(frames[name], errors="coerce").to_numpy(dtype=float)
        keep = (steps >= 0) & (steps < length) & np.isfinite(values)
        out = {}
        for person, group in pd.DataFrame({"who": frames["subject_id"].astype(str).to_numpy()[keep], "step": steps[keep], "value": values[keep]}).groupby("who"):
            line = np.full(length, np.nan)
            means = group.groupby("step")["value"].mean()
            line[means.index.to_numpy()] = means.to_numpy()
            out[str(person)] = self._smoothed(line)
        return out

    def _check_rate(self, frames: pd.DataFrame, name: str) -> None:
        gaps = [np.diff(np.unique(times.to_numpy(dtype=float))) for _, times in frames.groupby(frames["subject_id"].astype(str))["t_start"]]
        gaps = np.concatenate(gaps) if gaps else np.array([])
        if not len(gaps):
            return
        step = float(np.median(gaps))
        filled = 1 / (step * self.rate_hz)
        if filled < self.min_valid:
            raise MacawError(
                f"series {name} has a frame about every {step:.3g} s, so at rate_hz {self.rate_hz:g} only about {filled:.0%} of the steps "
                f"hold one, below min_valid {self.min_valid:.0%}, and every window would be left out; set rate_hz to at most {1 / step:.3g}"
            )

    def _smoothed(self, line: np.ndarray) -> np.ndarray:
        present = np.isfinite(line)
        kernel = np.ones(self.smooth)
        total = np.convolve(np.where(present, line, 0.0), kernel, mode="same")
        count = np.convolve(present.astype(float), kernel, mode="same")
        with np.errstate(invalid="ignore", divide="ignore"):
            smoothed = total / count
        return np.where(present, smoothed, np.nan)

    def starts(self, length: int) -> np.ndarray:
        """Each window's first sample: consecutive windows that leave room for the largest lag."""
        n = max(0, (length - self.win - self.lag) // self.win + 1) if length >= self.win + self.lag else 0
        return np.arange(n) * self.win

    def pieces(self, line: np.ndarray, starts: np.ndarray, leads: bool) -> np.ndarray:
        """(window, lag, sample) pieces; at a negative lag the leading and following series swap, as rMEA's MEAccf has it."""
        shift = np.abs(self.lags)
        offset = np.where(self.lags >= 0, 0, shift) if leads else np.where(self.lags >= 0, shift, 0)
        index = starts[:, None, None] + offset[None, :, None] + np.arange(self.win)[None, None, :]
        return line[index]

    def valid(self, line: np.ndarray, starts: np.ndarray) -> np.ndarray:
        index = starts[:, None] + np.arange(self.win)[None, :]
        return np.isfinite(line[index]).mean(axis=1) >= self.min_valid


def absolute_z(a: np.ndarray, b: np.ndarray, spec: str) -> np.ndarray:
    """|Fisher z| of the Pearson correlation over the samples both pieces have; empty below three samples or where one is flat."""
    present_a, present_b = np.isfinite(a), np.isfinite(b)
    a0, b0 = np.where(present_a, a, 0.0), np.where(present_b, b, 0.0)
    fa, fb = present_a.astype(float), present_b.astype(float)
    n = np.einsum(spec, fa, fb)
    sa, sb = np.einsum(spec, a0, fb), np.einsum(spec, fa, b0)
    saa, sbb, sab = np.einsum(spec, a0 * a0, fb), np.einsum(spec, fa, b0 * b0), np.einsum(spec, a0, b0)
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = sab - sa * sb / n
        var_a, var_b = saa - sa * sa / n, sbb - sb * sb / n
        r = cov / np.sqrt(var_a * var_b)
        r = np.where((n >= 3) & (var_a > 1e-12 * np.maximum(saa, 1)) & (var_b > 1e-12 * np.maximum(sbb, 1)), r, np.nan)
        return np.abs(np.clip(np.arctanh(np.clip(r, -1.0, 1.0)), -10.0, 10.0))


def _standardised(line: np.ndarray | None) -> np.ndarray | None:
    if line is None:
        return None
    sd = np.nanstd(line)
    return (line - np.nanmean(line)) / sd if np.isfinite(sd) and sd > 0 else line


def _window_values(z: np.ndarray) -> dict[str, np.ndarray]:
    """Per window (last axis the lags): the mean over the lags and the largest."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return {"mean_z": np.nanmean(z, axis=-1), "peak_z": np.nanmax(z, axis=-1)}


def _pair(a, b, grid: Grid, controls: int, rng, pool_a: dict, pool_b: dict) -> dict:
    empty = {"windows": 0, "mean_z": np.nan, "peak_z": np.nan, "peak_lag_s": np.nan}
    for statistic in STATISTICS:
        for control in ("shuffled", "pseudo"):
            empty.update({f"{statistic}_{control}_p": np.nan, f"{statistic}_{control}_es": np.nan})
    empty.update({"shuffles": 0, "pseudo_pairs": 0})
    if a is None or b is None:
        return empty
    a, b = _standardised(a), _standardised(b)
    starts = grid.starts(min(len(a), len(b)))
    starts = starts[grid.valid(a, starts) & grid.valid(b, starts)]
    if not len(starts):
        return empty
    pa, pb = grid.pieces(a, starts, True), grid.pieces(b, starts, False)
    # every window of one against every window of the other; the pair itself is the diagonal
    every = absolute_z(pa, pb, "alw,blw->abl")
    per = _window_values(every)
    diagonal = np.arange(len(starts))
    real = {statistic: float(np.nanmean(per[statistic][diagonal, diagonal])) for statistic in STATISTICS}
    peaks = every[diagonal, diagonal]
    usable = np.isfinite(peaks).any(axis=1)
    lags = grid.lags[np.nanargmax(np.where(np.isfinite(peaks[usable]), peaks[usable], -np.inf), axis=1)] if usable.any() else np.array([])
    out = {**empty, "windows": int(len(starts)), **real, "peak_lag_s": float(np.median(lags) / grid.rate_hz) if len(lags) else np.nan}
    orders = derangements(len(starts), controls, rng)
    if len(orders):
        for statistic in STATISTICS:
            null = np.nanmean(per[statistic][diagonal[None, :], orders], axis=1)
            out[f"{statistic}_shuffled_p"], out[f"{statistic}_shuffled_es"] = against(real[statistic], null)
        out["shuffles"] = int(len(orders))
    null = _pseudo_null(pool_a, pool_b, grid, controls, rng, starts)
    if len(null):
        for statistic in STATISTICS:
            out[f"{statistic}_pseudo_p"], out[f"{statistic}_pseudo_es"] = against(real[statistic], null[statistic])
        out["pseudo_pairs"] = int(len(null["mean_z"]))
    return out


def _pseudo_pool(data, series: str, grid: Grid) -> dict[str, dict[str, tuple[str, np.ndarray]]]:
    """Each role's series in the other recordings of the same task by other families: {role: {recording: (family, series)}}."""
    own = data.entities
    task = own.get("task")
    family = own.get("group_id") if _known(own.get("group_id")) else data.recording_id
    pool: dict[str, dict[str, tuple[str, np.ndarray]]] = {}
    for other in data.others():
        theirs = other.entities
        if _known(task) and theirs.get("task") != task:
            continue
        their_family = theirs.get("group_id") if _known(theirs.get("group_id")) else other.recording_id
        if their_family == family:
            continue
        for person, line in grid.series(other, series).items():
            pool.setdefault(person, {})[other.recording_id] = (their_family, _standardised(line))
    return pool


def _known(value) -> bool:
    return value is not None and not (isinstance(value, float) and np.isnan(value)) and value != ""


def _pseudo_null(pool_a: dict, pool_b: dict, grid: Grid, controls: int, rng, own: np.ndarray) -> dict[str, np.ndarray]:
    """Pseudo pairs' statistics (each role from another family, the two families different) over those of the pair's windows they have."""
    combos = [(ra, rb) for ra, rb in itertools.product(sorted(pool_a), sorted(pool_b)) if ra != rb and pool_a[ra][0] != pool_b[rb][0]]
    if len(combos) > controls:
        combos = [combos[i] for i in sorted(rng.choice(len(combos), size=controls, replace=False))]
    values = {statistic: [] for statistic in STATISTICS}
    for ra, rb in combos:
        a, b = pool_a[ra][1], pool_b[rb][1]
        starts = own[own + grid.win + grid.lag <= min(len(a), len(b))]
        starts = starts[grid.valid(a, starts) & grid.valid(b, starts)]
        if not len(starts):
            continue
        per = _window_values(absolute_z(grid.pieces(a, starts, True), grid.pieces(b, starts, False), "klw,klw->kl"))
        for statistic in STATISTICS:
            values[statistic].append(float(np.nanmean(per[statistic])))
    return {statistic: np.asarray(found) for statistic, found in values.items()} if values["mean_z"] else {}


def _describe(data, series: str, window_s: float, max_lag_s: float, min_valid: float) -> None:
    data.describe("windows", f"Windows of {window_s:g} s in which both people's {series} had at least {min_valid:.0%} of its samples; the others were left out.", "count")
    data.describe("mean_z", (
        f"Synchrony: the absolute Fisher z of the Pearson correlation between subject_id's and subject_id_b's {series}, averaged "
        f"over every lag from -{max_lag_s:g} to +{max_lag_s:g} s and over the windows. {CONDITION}"
    ))
    data.describe("peak_z", f"Peak synchrony: the largest absolute Fisher z among the lags of each window, averaged over the windows. {CONDITION}")
    data.describe("peak_lag_s", "Median over the windows of the lag at which each window's largest absolute z lies; positive where subject_id_b follows subject_id.", "s")
    for statistic, said in (("mean_z", "synchrony"), ("peak_z", "peak synchrony")):
        data.describe(f"{statistic}_shuffled_p", (
            f"Share of the shuffles, counting the pair itself, whose {said} is at least the pair's: each shuffle pairs every window of "
            "subject_id with another window of subject_id_b. Holds only where the task gives the two people no timing in common."
        ))
        data.describe(f"{statistic}_shuffled_es", f"The pair's {said} less the shuffles' mean, over their standard deviation.")
        data.describe(f"{statistic}_pseudo_p", (
            f"Share of the pseudo pairs, counting the pair itself, whose {said} is at least the pair's: a person of subject_id's role "
            "and one of subject_id_b's role from two other families, recorded in the same task (and, in a named segment, the same segment), "
            "over those of the pair's windows both have."
        ))
        data.describe(f"{statistic}_pseudo_es", f"The pair's {said} less the pseudo pairs' mean, over their standard deviation.")
    data.describe("shuffles", "Shuffles of the windows the shuffled control drew; with n windows there are no more than about n!/e.", "count")
    data.describe("pseudo_pairs", "Pseudo pairs the pseudo-pair control compared with.", "count")


def _methods(settings: dict) -> str:
    smoothing = f", smoothed with a moving average over {settings['smooth_s']:g} s" if settings["smooth_s"] > 0 else ""
    return (
        f"The synchrony of each two participants' {settings['series']} was computed as windowed lagged cross-correlation "
        "[boker2002; kleinbub2021]: each series was averaged to "
        f"{settings['rate_hz']:g} Hz{smoothing}, and in consecutive non-overlapping windows of {settings['window_s']:g} s the "
        f"Pearson correlation of the two series was computed at every lag up to {settings['max_lag_s']:g} s in either direction, "
        "Fisher-z transformed and taken as its absolute value, over the samples both series had; windows in which either "
        f"series had less than {settings['min_valid']:.0%} of its samples were left out. A pair's synchrony was the mean over "
        "lags and windows, and its peak synchrony the mean over windows of each window's largest value [boker2002]. Each was "
        "compared with two controls: the pair's windows shuffled against each other, every window of one person with another "
        f"window of the other (up to {settings['controls']} shuffles), which holds only where the task gives the two "
        "people no timing in common [ramseyer2011]; and pseudo pairs, a person of each role from two other families recorded in "
        f"the same task (up to {settings['controls']}), over those of the pair's own windows both had [bernieri1988]. The p value was the share of the control values, the "
        "pair's own included, at or above the pair's, and the effect size the pair's value less their mean over their standard "
        "deviation."
    )


BUILTIN = Builtin(synchrony, _methods, SHORT)
