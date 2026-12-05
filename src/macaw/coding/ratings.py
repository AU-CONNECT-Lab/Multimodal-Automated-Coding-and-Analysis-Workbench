"""Ratings of whole recordings side by side: the model's versions and people's own scores, and how far they agree."""

from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from macaw.coding.llm.evidence import (
    EVIDENCE_COLUMNS, EVIDENCE_NAME, FRAME, LINE, NO_FRAME, NO_LINE, NO_LIST, NO_QUOTE, NOT_IN_LINE, NOTHING_SEEN, OTHER_SPEAKER, RUNS_ON,
)
from macaw.coding.llm.rate import ANSWER_COLUMNS, ANSWERS_NAME, PROMPT_COLUMNS, PROMPTS_NAME, RATE_STEP, RATINGS_NAME, WHOLE
from macaw.coding.scales import RatingScale, read_scales
from macaw.exceptions import ConfigError, MacawError
from macaw.project.layout import layout_for
from macaw.project.recording import ENTITY_NAMES, recording_entities
from macaw import people_tables

PEOPLE_COLUMNS = ("recording", "segment", "scale", "coder", "score")
MODEL, PERSON = "model", "person"
TABLE_COLUMNS = [
    "recording_id", *ENTITY_NAMES, "segment", "scale", "person", "rater", "rater_kind", "score", "score_sd", "score_min",
    "score_max", "n_answers", "n_asked", "not_rated",
]
# answers.csv carries the recording's entities after its id, as scores.csv does
ANSWER_TABLE_COLUMNS = ["recording_id", *ENTITY_NAMES, *ANSWER_COLUMNS[1:]]
PROMPT_TABLE_COLUMNS = ["recording_id", *ENTITY_NAMES, *PROMPT_COLUMNS[1:]]
EVIDENCE_TABLE_COLUMNS = ["recording_id", *ENTITY_NAMES, *EVIDENCE_COLUMNS[1:]]
STATISTICS = ("icc", "kappa", "exact", "within_one")
_UNIT = ["recording_id", "segment"]


def known_scales(config) -> dict[str, RatingScale]:
    """Every scale the versions under coding.ratings define; one defined twice must say the same person and range."""
    found: dict[str, RatingScale] = {}
    for name, version in config.coding.ratings.items():
        for scale in read_scales(version.scales).scales:
            seen = found.get(scale.scale)
            if seen is not None and (seen.person, seen.low, seen.high) != (scale.person, scale.low, scale.high):
                raise ConfigError(
                    f"scale {scale.scale} rates {seen.person} from {seen.low} to {seen.high} in one version's scales and "
                    f"{scale.person} from {scale.low} to {scale.high} in {name}'s; the same scale has to say the same"
                )
            found.setdefault(scale.scale, scale)
    return found


def model_ratings(config, recording_ids: list[str]) -> pd.DataFrame:
    frames = _artifacts(config, recording_ids, RATINGS_NAME)
    if not frames:
        return pd.DataFrame(columns=TABLE_COLUMNS)
    table = pd.concat(frames, ignore_index=True).assign(rater_kind=MODEL)
    return table.reindex(columns=TABLE_COLUMNS)


def model_answers(config, recording_ids: list[str]) -> pd.DataFrame:
    frames = _artifacts(config, recording_ids, ANSWERS_NAME)
    if not frames:
        return pd.DataFrame(columns=ANSWER_TABLE_COLUMNS)
    return _with_entities(config, pd.concat(frames, ignore_index=True)).reindex(columns=ANSWER_TABLE_COLUMNS)


def model_prompts(config, recording_ids: list[str]) -> pd.DataFrame:
    frames = _artifacts(config, recording_ids, PROMPTS_NAME)
    if not frames:
        return pd.DataFrame(columns=PROMPT_TABLE_COLUMNS)
    return _with_entities(config, pd.concat(frames, ignore_index=True)).reindex(columns=PROMPT_TABLE_COLUMNS)


def model_evidence(config, recording_ids: list[str]) -> pd.DataFrame:
    """The lines each answer cited, from the versions that ask for evidence."""
    frames = _artifacts(config, recording_ids, EVIDENCE_NAME)
    if not frames:
        return pd.DataFrame(columns=EVIDENCE_TABLE_COLUMNS)
    return _with_entities(config, pd.concat(frames, ignore_index=True)).reindex(columns=EVIDENCE_TABLE_COLUMNS)


def _with_entities(config, table: pd.DataFrame) -> pd.DataFrame:
    """Each row given its recording's entities, read from the recording's name."""
    table = table.copy()
    for name in ENTITY_NAMES:
        table[name] = pd.Series([None] * len(table), index=table.index, dtype=object)
    for rid in table["recording_id"].dropna().unique():
        entities = recording_entities(str(rid), config)
        mine = table["recording_id"] == rid
        for name in ENTITY_NAMES:
            table.loc[mine, name] = entities.get(name)
    return table


def _artifacts(config, recording_ids: list[str], name: str) -> list[pd.DataFrame]:
    layout = layout_for(config, create=False)
    frames = []
    for rid in recording_ids:
        for version in config.coding.ratings:
            path = layout.artifacts_dir(rid, f"{RATE_STEP}{version}") / name
            if path.is_file():
                frames.append(pd.read_parquet(path))
    return [frame for frame in frames if not frame.empty]


def people_ratings(config, scales: dict[str, RatingScale], recordings: list[str]) -> pd.DataFrame:
    """project.ratings read and checked line by line; no table, no rows. Columns beyond the five are kept."""
    path = Path(config.project.ratings)
    if not path.is_file():
        return pd.DataFrame(columns=[*TABLE_COLUMNS])
    frame = people_tables.read_csv(path, dtype=str, keep_default_na=False)
    frame.columns = [str(column).strip() for column in frame.columns]
    missing = [column for column in PEOPLE_COLUMNS if column not in frame.columns]
    if missing:
        raise ConfigError(f"{path} has no {', '.join(missing)} column; it needs {', '.join(PEOPLE_COLUMNS)}")
    frame = frame.apply(lambda column: column.str.strip())
    frame = frame[(frame != "").any(axis=1)]
    versions = set(config.coding.ratings)
    step = float(config.project.ratings_step)
    scores = []
    for index, row in frame.iterrows():
        line = index + 2   # the header is line 1
        where = f"{path} line {line}"
        if row["recording"] not in recordings:
            raise ConfigError(f"{where}: {row['recording']} is not one of this project's recordings")
        scale = scales.get(row["scale"])
        if scale is None:
            raise ConfigError(f"{where}: no version under coding.ratings defines a scale {row['scale']}")
        if not row["coder"]:
            raise ConfigError(f"{where}: a score needs the coder who gave it")
        if row["coder"] in versions:
            raise ConfigError(f"{where}: {row['coder']} is the name of a version under coding.ratings; give the coder another name")
        try:
            value = float(row["score"])
        except ValueError:
            raise ConfigError(f"{where}: score '{row['score']}' is not a number") from None
        if not _on_step(value, step) or not scale.low <= value <= scale.high:
            raise ConfigError(f"{where}: {row['scale']} takes {_steps_said(step)} from {scale.low} to {scale.high}, not {row['score']}")
        scores.append(value)
    twice = frame.duplicated(subset=["recording", "segment", "scale", "coder"], keep=False)
    if twice.any():
        lines = ", ".join(str(index + 2) for index in frame.index[twice])
        raise ConfigError(f"{path}: the same coder scored the same recording, segment and scale more than once (lines {lines})")
    extra = [column for column in frame.columns if column not in PEOPLE_COLUMNS]
    out = pd.DataFrame({
        "recording_id": frame["recording"].to_numpy(), "segment": frame["segment"].to_numpy(), "scale": frame["scale"].to_numpy(),
        "person": [scales[name].person for name in frame["scale"]], "rater": frame["coder"].to_numpy(), "rater_kind": PERSON,
        "score": np.asarray(scores, dtype=float), "n_answers": 1, "n_asked": 1,
    })
    for column in extra:
        out[column] = frame[column].to_numpy()
    return out


def _on_step(value: float, step: float) -> bool:
    return abs(value / step - round(value / step)) < 1e-9


def _steps_said(step: float) -> str:
    return "whole scores" if step == 1 else f"scores in steps of {step:g}"


def ratings_table(config, recording_ids: list[str], all_recordings: list[str]) -> pd.DataFrame:
    """The model's versions and people's scores, one row per recording, segment, scale and rater, with each recording's
    entities and any column people added to their table."""
    scales = known_scales(config)
    people = people_ratings(config, scales, all_recordings)
    people = people[people["recording_id"].isin(recording_ids)]
    model = model_ratings(config, recording_ids)
    extra = [column for column in people.columns if column not in TABLE_COLUMNS]
    present = [frame for frame in (model, people) if not frame.empty]
    table = pd.concat(present, ignore_index=True) if present else pd.DataFrame(columns=TABLE_COLUMNS)
    table = table.reindex(columns=[*TABLE_COLUMNS, *extra])
    table["segment"] = table["segment"].fillna(WHOLE).astype(str)
    table = _with_entities(config, table)
    for column in extra:
        table[column] = table[column].astype(object)
    for rid in table["recording_id"].dropna().unique():
        mine = table["recording_id"] == rid
        for column in extra:
            values = set(people.loc[people["recording_id"] == rid, column])
            if len(values) > 1:
                raise ConfigError(f"{config.project.ratings}: {column} takes more than one value for {rid} ({', '.join(sorted(values))})")
            table.loc[mine, column] = values.pop() if values else None
    return table.sort_values(["recording_id", "segment", "scale", "rater_kind", "rater"], kind="stable").reset_index(drop=True)


def icc_a1(weights: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """ICC(A,1) of two raters, absolute agreement and a single rater, for each row of weights: how often each unit is drawn."""
    total = weights.sum(axis=1)
    sum_x, sum_y = weights @ x, weights @ y
    grand = (sum_x + sum_y) / (2 * total)
    rows = 2 * (weights @ ((x + y) / 2) ** 2 - grand**2 * total)
    columns = total * ((sum_x / total - grand) ** 2 + (sum_y / total - grand) ** 2)
    error = weights @ (x**2 + y**2) - 2 * grand**2 * total - rows - columns
    with np.errstate(divide="ignore", invalid="ignore"):
        ms_rows, ms_error = rows / (total - 1), error / (total - 1)
        below = ms_rows + ms_error + 2 * (columns - ms_error) / total
        return np.where(below > 0, (ms_rows - ms_error) / below, np.nan)


def linear_kappa(weights: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Cohen's kappa with disagreement weighted by how many points two scores lie apart."""
    total = weights.sum(axis=1)
    values = np.unique(np.concatenate([x, y]))
    apart = np.abs(values[:, None] - values[None, :])
    given_x = (x[:, None] == values[None, :]).astype(float)
    given_y = (y[:, None] == values[None, :]).astype(float)
    share_x, share_y = (weights @ given_x) / total[:, None], (weights @ given_y) / total[:, None]
    observed = (weights @ np.abs(x - y)) / total
    expected = np.einsum("bi,ij,bj->b", share_x, apart, share_y)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(expected > 0, 1.0 - observed / expected, np.nan)


def pair_statistics(weights: np.ndarray, x: np.ndarray, y: np.ndarray, two_point: bool) -> dict[str, np.ndarray]:
    total = weights.sum(axis=1)
    near = np.full(len(weights), np.nan) if two_point else (weights @ (np.abs(x - y) <= 1).astype(float)) / total
    return {
        "icc": icc_a1(weights, x, y), "kappa": linear_kappa(weights, x, y),
        "exact": (weights @ (x == y).astype(float)) / total, "within_one": near,
    }


def draws(groups: np.ndarray, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """How often each unit is drawn in each bootstrap sample, whole groups at a time."""
    names, index = np.unique(groups, return_inverse=True)
    counts = rng.multinomial(len(names), np.full(len(names), 1.0 / len(names)), size=n_boot)
    return counts[:, index].astype(float)


def rating_agreement(
    table: pd.DataFrame, scales: dict[str, RatingScale], *, raters: list[str] | None = None, cluster: str | None = None,
    n_boot: int = 2000, seed: int = 0, level: float = 0.95,
) -> pd.DataFrame:
    """Per scale and pair of raters, over the recordings and segments both scored: n, ICC(A,1), linearly weighted kappa,
    exact agreement and agreement within one point, each with a percentile bootstrap interval."""
    if cluster is not None and cluster not in table.columns:
        known = ", ".join(column for column in table.columns if column in ENTITY_NAMES or column not in TABLE_COLUMNS)
        raise MacawError(f"no column {cluster} to resample by; the columns are: {known}")
    rows = []
    scored = table.dropna(subset=["score"])
    for scale_name, own in scored.groupby("scale", sort=True):
        scale = scales.get(scale_name)
        names = sorted(set(own["rater"]) & set(raters) if raters else set(own["rater"]))
        wide = own.pivot_table(index=_UNIT, columns="rater", values="score", aggfunc="first")
        groups = own.drop_duplicates(_UNIT).set_index(_UNIT)[cluster] if cluster else None
        for position, left in enumerate(names):
            for right in names[position + 1:]:
                both = wide[[left, right]].dropna()
                row = {"scale": scale_name, "person": scale.person if scale else None, "rater_a": left, "rater_b": right, "n": len(both)}
                # a model's median of an even number of answers, or a person's half point, never equals a whole score
                row["n_between"] = int((both % 1 != 0).any(axis=1).sum())
                if cluster:
                    labels = groups.reindex(both.index)
                    if labels.isna().any():
                        raise MacawError(f"{cluster} is blank for some recordings; every recording needs one to resample by")
                    row["n_clusters"] = int(labels.nunique())
                x, y = both[left].to_numpy(dtype=float), both[right].to_numpy(dtype=float)
                two_point = scale is not None and scale.high - scale.low <= 1
                found = pair_statistics(np.ones((1, len(x))), x, y, two_point) if len(x) else {key: np.array([np.nan]) for key in STATISTICS}
                spread = {}
                if len(x) >= 2 and n_boot:
                    rng = np.random.default_rng([seed, zlib.crc32(f"{scale_name}|{left}|{right}".encode())])
                    units = labels.astype(str).to_numpy() if cluster else np.arange(len(x)).astype(str)
                    spread = pair_statistics(draws(units, n_boot, rng), x, y, two_point)
                tail = (1.0 - level) / 2.0 * 100.0
                for key in STATISTICS:
                    row[key] = float(found[key][0])
                    finite = spread.get(key, np.array([]))
                    finite = finite[np.isfinite(finite)]
                    row[f"{key}_low"] = float(np.percentile(finite, tail)) if finite.size else np.nan
                    row[f"{key}_high"] = float(np.percentile(finite, 100.0 - tail)) if finite.size else np.nan
                rows.append(row)
    columns = ["scale", "person", "rater_a", "rater_b", "n", "n_between", *(["n_clusters"] if cluster else [])]
    columns += [name for key in STATISTICS for name in (key, f"{key}_low", f"{key}_high")]
    return pd.DataFrame(rows, columns=columns)


BETWEEN_NOTE = (
    "Where 'between' is above 0, one rater gave scores off the whole points, which rarely equal the other's, "
    "so exact is low by construction; read ICC(A,1) and within 1."
)


def format_agreement(found: pd.DataFrame) -> str:
    if found.empty:
        return "no scale was scored by two raters on the same recordings"
    blocks = []
    for scale, own in found.groupby("scale", sort=False):
        shown = pd.DataFrame({"rater_a": own["rater_a"], "rater_b": own["rater_b"], "n": own["n"], "between": own["n_between"]})
        if "n_clusters" in own.columns:
            shown["clusters"] = own["n_clusters"]
        for key, title in (("icc", "ICC(A,1)"), ("kappa", "kappa"), ("exact", "exact"), ("within_one", "within 1")):
            shown[title] = [_interval(*values) for values in own[[key, f"{key}_low", f"{key}_high"]].itertuples(index=False)]
        block = f"{scale} ({own['person'].iloc[0]})\n{shown.to_string(index=False)}"
        if (own["n_between"] > 0).any():
            block += f"\n{BETWEEN_NOTE}"
        blocks.append(block)
    return "\n\n".join(blocks)


def _interval(value: float, low: float, high: float) -> str:
    if not np.isfinite(value):
        return "-"
    return f"{value:.2f} [{low:.2f}, {high:.2f}]" if np.isfinite(low) else f"{value:.2f}"


RATING_DICTIONARY_COLUMNS = ["column", "meaning", "unit", "missing", "step", "settings"]
_SEGMENT = (
    "The segment of the project's segments table the score is for.", None, "Empty for a score of the whole analysed part of the recording.",
)
_SCALE = ("The rating scale; its settings give the person it rates and its range.", None, "Never empty.")
_NOT_A_PERSON = "Empty for a person's score, "
SCORE_COLUMNS: dict[str, tuple[str, str | None, str]] = {
    "segment": _SEGMENT,
    "scale": _SCALE,
    "person": ("The person the scale rates: one of the project's roles, or all for everyone together.", None, "Never empty."),
    "rater": (
        "Who gave the score: a version of the language model under coding.ratings, or a coder named in the project's ratings table.",
        None, "Never empty.",
    ),
    "rater_kind": ("Whether the rater is a version of the model or a person.", None, "Never empty."),
    "score": (
        "The score: for a version of the model, the median of its answers that gave a whole score in the scale's range; for a person, "
        "their score, a multiple of project.ratings_step.", "points",
        "Empty for a model's score where none of its answers gave a whole score in the scale's range; answers.csv holds each answer.",
    ),
    "score_sd": (
        "Standard deviation of the scores in the model's answers.", "points",
        f"{_NOT_A_PERSON}and for a model's score resting on fewer than two answers that gave a score.",
    ),
    "score_min": ("Lowest score among the model's answers.", "points", f"{_NOT_A_PERSON}and where none of the model's answers gave a score."),
    "score_max": ("Highest score among the model's answers.", "points", f"{_NOT_A_PERSON}and where none of the model's answers gave a score."),
    "n_answers": (
        "How many of the model's answers gave a whole score in the scale's range; 1 for a person's score.", "count",
        "Never empty. 0 means no answer gave a score, so the score is empty.",
    ),
    "n_asked": (
        "How many times the model was asked this scale (coding.llm.n_samples); 1 for a person's score. 0 where it was not asked "
        "(not_rated says why).", "count", "Never empty.",
    ),
    "not_rated": (
        "Why the model was not asked this scale in this segment: no person corrected the transcript, nothing was said, the "
        "recording has no such segment, the segment reaches outside the analysed part, or the excerpts table marks no stretch "
        "with a line in it; for a version shown frames alone, no frame of the video falls in it, or the excerpts table marks no "
        "stretch with a frame in it.", None,
        "Empty where the scale was asked, and for a person's score.",
    ),
}
_NO_COUNT = "Empty where the server gave no count, and for answers rated before these counts were kept."
ANSWER_COLUMNS_SAID: dict[str, tuple[str, str | None, str]] = {
    "segment": _SEGMENT,
    "scale": _SCALE,
    "rater": ("The version of the language model under coding.ratings that answered.", None, "Never empty."),
    "sample": (
        "Which of the model's answers to this scale it is, from 0; where the server takes a seed, each answer is asked with "
        "coding.llm.seed plus this number.", None, "Never empty.",
    ),
    "score": ("The whole score the answer gave.", "points", "Empty where the answer gave no whole score in the scale's range; problem says why."),
    "problem": (
        "Why the answer gave no score: unreadable (no score found in it), not a whole number, outside the range, or cut off (it stopped "
        "at coding.llm.max_tokens before a score came).", None, "Empty where the answer gave a score.",
    ),
    "reason": (
        "The reason the model gave with its score.", None,
        "Empty when the version did not ask for reasons (coding.llm.reasons), or the answer gave none.",
    ),
    "answer": ("The model's whole answer as the server sent it back.", None, "Empty where the server sent back no text."),
    "prompt_tokens": ("Tokens the server counted in the text sent, instructions and transcript together.", "tokens", _NO_COUNT),
    "completion_tokens": (
        "Tokens the model generated for this answer, any reasoning before the answer included; an answer that reached "
        "coding.llm.max_tokens was cut off.", "tokens", _NO_COUNT,
    ),
    "reasoning_tokens": (
        "Tokens of those generated that went to reasoning before the answer: the server's count, or, where it sends the reasoning "
        "back without a count, the generated tokens shared out by the length of the reasoning and of the answer.", "tokens",
        "Empty where the server gave neither a count nor the reasoning, and for answers rated before these counts were kept.",
    ),
    "seconds": (
        "Seconds from sending the request to its whole answer, its wait in the server's queue and any further tries included.", "s",
        "Empty for answers rated before the time was kept.",
    ),
    "n_evidence": (
        "How many lines and frames the answer cited as its evidence, together; evidence.csv holds each.", "count",
        f"Empty when the version does not ask for evidence (evidence under coding.ratings), or the answer gave {NO_LIST}. 0 means "
        "it cited none.",
    ),
    "n_evidence_lines": (
        "How many lines of the transcript the answer cited as its evidence; for a version shown frames alone, each one a line it "
        "was never shown.", "count",
        f"Empty when the version does not ask for evidence, or the answer gave {NO_LIST}.",
    ),
    "n_evidence_frames": (
        "How many frames of the video the answer cited as its evidence; 0 where the version shows none.", "count",
        f"Empty when the version does not ask for evidence, or the answer gave {NO_LIST}.",
    ),
    "n_evidence_frames_same_words": (
        "How many of the frames the answer cited it gave the same words on what they show as another frame it cited, once "
        "case and punctuation are set aside; such words may describe the scene rather than each frame.", "count",
        f"Empty when the version does not ask for evidence, or the answer gave {NO_LIST}.",
    ),
    "evidence_problem": (
        f"The checks the cited lines and frames failed, each with how many failed it: {NO_LINE}, {OTHER_SPEAKER} than the one the "
        f"scale rates, {NO_QUOTE}, {RUNS_ON}, or {NOT_IN_LINE} for a line; {NO_FRAME} or {NOTHING_SEEN} for a frame; or {NO_LIST}. "
        "The score is kept either way.", None,
        "Empty where every cited line and frame passed, and when the version does not ask for evidence.",
    ),
}
_FOR_A_FRAME = f"Empty for a frame, and where the line does not exist ({NO_LINE})."
_FOR_A_LINE = f"Empty for a line, and where the frame was not shown ({NO_FRAME})."
EVIDENCE_COLUMNS_SAID: dict[str, tuple[str, str | None, str]] = {
    "segment": _SEGMENT,
    "scale": _SCALE,
    "rater": ("The version of the language model under coding.ratings that answered.", None, "Never empty."),
    "sample": ("Which of the model's answers to this scale cited the line or frame, as in answers.csv.", None, "Never empty."),
    "kind": (f"What the answer cited: {LINE}, a line of the transcript, or {FRAME}, a frame of the video.", None, "Never empty."),
    "line": (
        "The number of the line cited, as the transcript sent to the model numbered its lines from 1.", None,
        "Empty for a frame, and where the answer gave something other than a whole number.",
    ),
    "speaker": ("Who said the line, as the transcript named them.", None, _FOR_A_FRAME),
    "t_start": ("When the line starts, in seconds on the recording's clock.", "s", _FOR_A_FRAME),
    "t_end": ("When the line ends, in seconds on the recording's clock.", "s", _FOR_A_FRAME),
    "quote": ("The words the answer copied from the line.", None, "Empty for a frame, and where the answer copied none."),
    "said": ("The line as the model was shown it.", None, _FOR_A_FRAME),
    "frame": (
        "The number of the frame cited, as the request numbered the frames it showed from 1, in time order.", None,
        "Empty for a line, and where the answer gave something other than a whole number.",
    ),
    "frame_t": ("The frame's time as the request gave it, in seconds on the recording's clock.", "s", _FOR_A_LINE),
    "frame_from": (
        "The recording whose video the frame was taken from: the one rated, or the one frames.from pairs it with.", None, _FOR_A_LINE,
    ),
    "frame_from_t": (
        "When the frame was taken, in seconds on the clock of the recording in frame_from; frame_t where that is the one rated.", "s",
        _FOR_A_LINE,
    ),
    "seen": ("The words the answer gave on what the frame shows.", None, "Empty for a line, and where the answer gave none."),
    "seen_elsewhere": (
        "Whether the answer gave the same words, once case and punctuation are set aside, for another frame it cited; not a "
        "failed check.", None, f"Empty for a line; false where the frame was not shown ({NO_FRAME}) or the answer gave no words.",
    ),
    "problem": (
        f"What failed: for a line, {NO_LINE}; {OTHER_SPEAKER}, where the scale rates one person and someone else said the line; "
        f"{NO_QUOTE}; {RUNS_ON}, the copied words found only across the line and the one before or after it, as where the "
        f"transcript split a sentence; or {NOT_IN_LINE}, the copied words not found in the line once case, punctuation and "
        f"spacing are set aside. For a frame, {NO_FRAME}, a number the request did not show; or {NOTHING_SEEN}. A frame's "
        "people are not checked. Several are joined by a semicolon.", None, "Empty where the line or frame passed every check.",
    ),
}
PROMPT_COLUMNS_SAID: dict[str, tuple[str, str | None, str]] = {
    "segment": _SEGMENT,
    "scale": _SCALE,
    "rater": ("The version of the language model under coding.ratings that was asked.", None, "Never empty."),
    "system": ("The instructions sent to the model for this scale, as they were sent.", None, "Never empty."),
    "user": (
        "The transcript and the question sent with the instructions, as they were sent; every answer to this scale in this "
        "recording and segment was asked with the same text.", None, "Never empty.",
    ),
}
_KIND_LEVELS = {MODEL: "a version of the language model under coding.ratings", PERSON: "a coder in the project's ratings table"}
_ENTITY_COLUMNS = ("recording_id", *ENTITY_NAMES)


def scores_dictionary(config, table: pd.DataFrame, base: Path) -> list[dict]:
    """One entry per column of scores.csv; the rater and scale entries hold each rater's settings and each scale's range, with
    files named from base, the project folder."""
    entries = [_rating_entry(column, SCORE_COLUMNS) for column in table.columns]
    for entry in entries:
        if entry["column"] == "rater_kind":
            entry["levels"] = _KIND_LEVELS
        elif entry["column"] not in SCORE_COLUMNS and entry["column"] not in _ENTITY_COLUMNS:
            entry.update(
                meaning="A column added to the project's ratings table, carried to every score of the recording.",
                missing="Empty for a recording no line of the ratings table gives it for.",
            )
    return _with_raters_and_scales(config, entries, table, base)


def answers_dictionary(config, answers: pd.DataFrame, base: Path) -> list[dict]:
    return _with_raters_and_scales(config, [_rating_entry(column, ANSWER_COLUMNS_SAID) for column in answers.columns], answers, base)


def evidence_dictionary(config, evidence: pd.DataFrame, base: Path) -> list[dict]:
    return _with_raters_and_scales(config, [_rating_entry(column, EVIDENCE_COLUMNS_SAID) for column in evidence.columns], evidence, base)


def prompts_dictionary(config, prompts: pd.DataFrame, base: Path) -> list[dict]:
    return _with_raters_and_scales(config, [_rating_entry(column, PROMPT_COLUMNS_SAID) for column in prompts.columns], prompts, base)


def _rating_entry(column: str, said: dict[str, tuple[str, str | None, str]]) -> dict:
    from macaw.project.dictionary import FIXED, PACKAGE, fixed_entry

    if column in said:
        meaning, unit, missing = said[column]
        return {"column": column, "meaning": meaning, "unit": unit, "missing": missing, "step": PACKAGE}
    if column in FIXED:
        return fixed_entry(column)
    return {"column": column, "step": PACKAGE}


def _with_raters_and_scales(config, entries: list[dict], table: pd.DataFrame, base: Path) -> list[dict]:
    for entry in entries:
        if entry["column"] == "rater":
            entry["settings"] = rater_settings(config, table, base)
        elif entry["column"] == "scale":
            entry["settings"] = scale_settings(config, table, base)
    return entries


def _shown(path, base: Path) -> str:
    """A file inside the project folder by its path from there, so the dictionary carries no one's own folders."""
    try:
        return Path(path).resolve().relative_to(Path(base).resolve()).as_posix()
    except ValueError:
        return str(path)


def rater_settings(config, table: pd.DataFrame, base: Path) -> dict:
    """Each rater in the table: a version's settings, from the manifest of each recording it rated, or a coder's table."""
    from macaw.project.dictionary import varying_settings
    from macaw.project.manifest import read_manifest

    layout = layout_for(config, create=False)
    kinds = table.groupby("rater")["rater_kind"].first().to_dict() if "rater_kind" in table.columns and len(table) else {}
    found: dict[str, dict] = {}
    for rater in sorted(set(table["rater"].dropna().astype(str))):
        if kinds.get(rater, MODEL) == PERSON:
            found[rater] = {"kind": PERSON, "table": _shown(config.project.ratings, base)}
            continue
        specs = {}
        for rid in sorted(set(table.loc[table["rater"] == rater, "recording_id"].astype(str))):
            spec = read_manifest(layout.manifest_fragment_path(rid, f"{RATE_STEP}{rater}")).specs[f"share_unread_answers_{rater}"]
            backend = " ".join(part for part in (spec.backend, spec.backend_version) if part) or None
            params = {key: value for key, value in spec.params.items() if key != "rating"}
            specs[rid] = {"step": f"{spec.extractor} {spec.extractor_version}", "backend": backend, **params}
        settings = varying_settings(specs)
        own = {"kind": MODEL, "scales_file": _shown(config.coding.ratings[rater].scales, base)}
        own.update(settings if isinstance(settings, dict) else {"by_recording": settings})
        found[rater] = own
    return found


def scale_settings(config, table: pd.DataFrame, base: Path) -> dict:
    """Each scale in the table with the person it rates, its range and the scales files that define it."""
    files: dict[str, list[str]] = {}
    for version in config.coding.ratings.values():
        for scale in read_scales(version.scales).scales:
            files.setdefault(scale.scale, [])
            if _shown(version.scales, base) not in files[scale.scale]:
                files[scale.scale].append(_shown(version.scales, base))
    scales = known_scales(config)
    return {
        name: {"person": scales[name].person, "range": [scales[name].low, scales[name].high], "defined_in": files.get(name, [])}
        for name in sorted(set(table["scale"].dropna().astype(str)))
        if name in scales
    }
