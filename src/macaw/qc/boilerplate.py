"""Methods text and BibTeX describing only the steps a project actually ran."""

from __future__ import annotations

import json
import re
from importlib.resources import files
from pathlib import Path

import yaml

from macaw import __version__
from macaw.config.schema import NO_TRANSCRIPT
from macaw.extractors.audio.content.asr import CORRECTED_CHECK, ASRExtractor
from macaw.extractors.audio.content.diarization import DIARIZER_GROUP, SHARED_MODE, others_take_turns
from macaw.extractors.prep import PREP_SAMPLE_RATE
from macaw.extractors.video.pose.kinematics import BODY_SIZE_QUANTILE
from macaw.project.manifest import FeatureManifest, FeatureSpec
from macaw.project.scale import pixel_power
from macaw.project.segments import read_segments

METHODS_NAME = "methods.md"
BIB_NAME = "references.bib"

# extractors in the order a reader meets them; anything else (plugins) follows
ORDER = (
    "prep.media", "prep.video", "prosody.frame", "prosody.voice_report", "prosody.turn_pairs", "prosody.standard_sets", "text.diarize", "text.asr", "text.features", "text.syntax",
    "turns.structure", "turns.transitions", "turns.entropy", "coding.layer_a", "coding.judge", "pose.detect", "pose.keypoints",
    "pose.kinematics", "pose.moving", "pose.gestures", "pose.kinematics3d", "pose.moving3d", "pose.gestures3d", "motion.mea", "pose.listening", "face.au", "face.au_check",
    "face.movement", "face.speaking", "face.shares", "gaze.target", "eyes.read", "objects.touch", "objects.position",
)
SECTIONS = {
    "prep": "Media", "prosody": "Voice", "text": "Speech", "turns": "Turn-taking", "coding": "Turn-taking",
    "pose": "Body", "motion": "Body", "face": "Face", "gaze": "Gaze", "eyes": "Gaze", "objects": "Objects",
}

# writers cite as [key] or [key; key]; render turns that into author-year and collects the keys
_CITATION = re.compile(r"\[([a-z0-9_]+(?:; [a-z0-9_]+)*)\]")


def recordings_scaled(config_path: Path, config) -> tuple[int, int]:
    """(recordings with a scale, recordings) in a project."""
    from macaw.config.loader import resolve_config
    from macaw.execution.runner import resolve_recordings
    from macaw.project.layout import layout_for
    from macaw.project.scale import recording_scale

    layout = layout_for(config, create=False)
    recording_ids = resolve_recordings(config, None)
    found = sum(recording_scale(resolve_config(config_path, recording_id=rid), layout, rid) is not None for rid in recording_ids)
    return found, len(recording_ids)


def recordings_short(config_path: Path, config) -> tuple[int, int]:
    """(prepared recordings shorter than their segment.keep_last_s, prepared recordings that set it)."""
    from macaw.config.loader import resolve_config
    from macaw.exceptions import MacawError
    from macaw.execution.runner import resolve_recordings
    from macaw.extractors.prep import SHORT_TOLERANCE_S, load_prep

    short = kept = 0
    for rid in resolve_recordings(config, None):
        own = resolve_config(config_path, recording_id=rid)
        if own.segment.keep_last_s is None:
            continue
        try:
            duration = load_prep(own, rid).duration_s
        except MacawError:
            continue
        kept += 1
        short += duration < own.segment.keep_last_s - SHORT_TOLERANCE_S
    return short, kept


def recordings_cut(config_path: Path, config) -> dict:
    """Over the prepared recordings: how many there are, the seconds cut out of each that had stretches cut out, and the
    names of the marks that cut them."""
    from macaw.config.loader import resolve_config
    from macaw.exceptions import MacawError
    from macaw.execution.runner import resolve_recordings
    from macaw.extractors.prep import load_prep
    from macaw.project.marks import marks_of

    found = {"recordings": 0, "cut_s": [], "names": set()}
    for rid in resolve_recordings(config, None):
        own = resolve_config(config_path, recording_id=rid)
        try:
            prep = load_prep(own, rid)
            marks = marks_of(own, rid)
        except MacawError:
            continue
        found["recordings"] += 1
        if prep.cuts:
            found["cut_s"].append(float(sum(end - start for start, end in prep.cuts)))
            found["names"] |= {mark.name for mark in marks if mark.name in own.segment.cut_marks and not mark.point}
    return found


def transcripts_corrected(config) -> tuple[int, int]:
    """(recordings whose last text.asr run read a corrected transcript, recordings text.asr ran on)."""
    from macaw.execution.runner import resolve_recordings
    from macaw.project.layout import layout_for

    layout = layout_for(config, create=False)
    corrected = transcribed = 0
    for rid in resolve_recordings(config, None):
        path = layout.warnings_path(rid, ASRExtractor.name)
        if not path.is_file():
            continue
        transcribed += 1
        corrected += any(item.get("check") == CORRECTED_CHECK for item in json.loads(path.read_text(encoding="utf-8")))
    return corrected, transcribed


def drift_corrected_files(config) -> tuple[int, int, int]:
    """(files whose drift was corrected, recordings they are in, recordings with an offset table)."""
    from macaw.execution.runner import resolve_recordings
    from macaw.media.align import drift_corrected, read_offset_table
    from macaw.project.layout import layout_for

    layout = layout_for(config, create=False)
    files = recordings = aligned = 0
    for rid in resolve_recordings(config, None):
        path = layout.offset_table_path(rid)
        if not path.is_file():
            continue
        aligned += 1
        found = sum(drift_corrected(result) for result in read_offset_table(path))
        files += found
        recordings += found > 0
    return files, recordings, aligned


def load_references() -> dict[str, dict]:
    return yaml.safe_load(files("macaw.qc").joinpath("references.yaml").read_text(encoding="utf-8"))


def write_methods(
    manifest: FeatureManifest, config, out_dir: Path, *, scaled: tuple[int, int] | None = None, looked: dict | None = None,
    corrected: tuple[int, int] | None = None, drifted: tuple[int, int, int] | None = None, own: str = "",
    short: tuple[int, int] | None = None, cut: dict | None = None, analyses: list[dict] | None = None,
) -> tuple[Path, Path]:
    references = with_versions(load_references(), manifest)
    sections = describe(manifest, config, scaled=scaled, looked=looked, corrected=corrected, drifted=drifted, own=own, short=short, cut=cut)
    if analyses:
        sections["Analyses"] = [_analysis(found) for found in analyses]
    text, used = render(sections, references)
    out_dir.mkdir(parents=True, exist_ok=True)
    methods = out_dir / METHODS_NAME
    methods.write_text(text, encoding="utf-8")
    bib = out_dir / BIB_NAME
    bib.write_text("\n".join(to_bibtex(key, references[key]) for key in used), encoding="utf-8")
    return methods, bib


def with_versions(references: dict[str, dict], manifest: FeatureManifest) -> dict[str, dict]:
    """Praat cited once for each version the steps ran, with that version's year."""
    found: dict[str, str | None] = {}
    for spec in manifest.specs.values():
        version, year = _praat_of(spec) if spec.backend == "parselmouth" else (None, None)
        if version:
            found[version] = found.get(version) or year
    entry = references["boersma_praat"]
    return {
        **references,
        **{_praat_key(version): {**entry, "version": version, **({"year": int(year)} if year else {})} for version, year in found.items()},
    }


def _praat_of(spec: FeatureSpec) -> tuple[str | None, str | None]:
    """The Praat version and year a step ran, as it wrote them down, or from the Parselmouth installed here where it is the
    one the step ran; Parselmouth carries one Praat."""
    ran = spec.software.get("Praat") or {}
    version, date = ran.get("version"), ran.get("date")
    if not version:
        try:
            import parselmouth
        except ImportError:
            return None, None
        if str(parselmouth.VERSION) != str(spec.backend_version):
            return None, None
        version, date = parselmouth.PRAAT_VERSION, parselmouth.PRAAT_VERSION_DATE
    year = re.search(r"\d{4}", str(date or ""))
    return version, year.group(0) if year else None


def _praat_key(version: str | None) -> str:
    return f"boersma_praat_{re.sub(r'[^0-9a-z]+', '_', version.lower())}" if version else "boersma_praat"


def describe(
    manifest: FeatureManifest, config, *, scaled: tuple[int, int] | None = None, looked: dict | None = None,
    corrected: tuple[int, int] | None = None, drifted: tuple[int, int, int] | None = None, own: str = "",
    short: tuple[int, int] | None = None, cut: dict | None = None,
) -> dict[str, list[str]]:
    """scaled, corrected, drifted, short and cut are what recordings_scaled, transcripts_corrected, drift_corrected_files,
    recordings_short and recordings_cut give;
    looked is qc.look.project_summary's; own is what settings_by_recording says."""
    by_extractor: dict[str, list[FeatureSpec]] = {}
    for spec in manifest.specs.values():
        by_extractor.setdefault(spec.extractor, []).append(spec)
    names = [name for name in ORDER if name in by_extractor] + sorted(set(by_extractor) - set(ORDER))
    sections: dict[str, list[str]] = {}
    things_described = False
    config = _with_object_models(by_extractor, config)
    for name in names:
        specs = by_extractor[name]
        rating = name.startswith("coding.rate.")
        writer = _WRITERS.get(name) or (_judge if name.startswith("coding.judge.") else _rating if rating else _plugin)
        text = writer(config, specs[0], {spec.name for spec in specs})
        if not text:
            continue
        if config.objects.names and _followed_things(config) in text:
            # the objects are described once, in the first paragraph that uses them
            if things_described:
                text = text.replace(_followed_things(config) + " ", "", 1)
            things_described = True
        if name == "text.asr" and corrected and corrected[0]:
            text += " " + _corrected(*corrected)
        if name == "prep.media" and drifted and drifted[0] and config.align.method == "gcc_phat":
            text += " " + _drifted(*drifted)
        if name == "prep.media" and short and short[0]:
            text += " " + _short(*short)
        if name == "prep.media" and cut and cut["cut_s"]:
            voices = next((spec.backend for spec in by_extractor.get("text.diarize", []) if spec.name == "n_voices_found"), None)
            text += " " + _cut(
                cut, config, rated=any(other.startswith("coding.rate.") for other in names), diarizer=voices,
                # objects.track writes no rows of its own; the steps reading what it followed do
                followed=any(other.startswith("objects.") for other in names),
            )
        sections.setdefault("Ratings" if rating else SECTIONS.get(name.split(".")[0], "Other features"), []).append(text)
    in_pixels = any(pixel_power(spec.unit) for spec in manifest.specs.values())
    if scaled and scaled[0] and in_pixels:
        sections.setdefault("Body", []).append(_converted(*scaled, config.project.units))
    found = read_segments(config)
    if found and sections:
        sections.setdefault("Segments", []).append(_segments(found))
    placed = signals_placed(config)
    if placed["files"]:
        sections.setdefault("Other signals", []).append(_signals(placed))
    if own and sections:
        sections.setdefault("Settings of individual recordings", []).append(own)
    if looked:
        sections.setdefault("Quality review", []).append(_looked(looked))
    return sections


def _looked(found: dict) -> str:
    where = "each recording" if found["recordings"] == 1 else f"{found['recordings']} recordings"
    text = (
        f"In {where}, the frames drawn for review were also shown to the vision language model {_listed(found['models'])} "
        f"({_listed(found['providers'])}). For each frame it was asked how many people were in view and, for each person the "
        "tracker had drawn, cut out with only that person's skeleton, whether it was a real person"
        + (f" and, given a description of the {_listed(found['described'])}, which of them it was" if found.get("described") else "")
        + ("; for each object outlined on the frame, cut out with its outline, it was asked whether it was that object" if found.get("things") else "")
        + "; a frame where its answers disagreed with the tracker was flagged for a person to check. "
        f"It flagged {found['flagged']} of {found['frames']} frames"
    )
    text += f", and a person confirmed {found['flagged_right']} of the {found['flagged_checked']} checked." if found["flagged_checked"] else "."
    if found.get("unread_frames"):
        text += f" For {found['unread_frames']} frames it gave no answer that could be read; these were neither flagged nor checked."
    if found["drawn_checked"]:
        text += (
            f" Of the frames it passed, {found['drawn_checked']} drawn at random were checked by a person, who found "
            f"{found['drawn_wrong']} of them wrong."
        )
    return text


def _analysis(found: dict) -> str:
    """found: an analysis's entry and what its last run did, as macaw.analysis.run.analyses_run gives it."""
    settings = found["settings"]
    given = f", with {_listed([f'{key} {value}' for key, value in settings.items()])}" if settings else ""
    within = " and within each of its named segments" if found["segmented"] else ""
    each = "the recording" if found["recordings"] == 1 else f"each of the {_count(found['recordings'])} recordings"
    from macaw.analysis.builtin import BUILTIN, effective

    builtin = BUILTIN.get(found["method"])
    if builtin is not None:
        return f"The index {found['name']} was computed for {each}{within}. " + builtin.methods(effective(builtin.function, settings))
    return (
        f"The index {found['name']} was computed for {each}{within} from the measures described above by "
        f"{found['method']}, a function written for this study{given}."
    )


def _segments(found: dict) -> str:
    names = sorted({segment.name for segments in found.values() for segment in segments})
    named = f" ({_listed(names)})" if len(names) <= 6 else ""
    where = "a recording" if len(found) == 1 else f"{len(found)} recordings"
    return (
        f"Within {where}, named segments{named} were set by hand, and every recording-level measure was computed again "
        "within each from the output of the whole recording, as if the recording had been cut at the segment's edges: an "
        "utterance, turn, code, look or blink that crossed an edge counted only with its part inside, a word where its middle "
        "fell, and turns, pauses and floor transfers were formed again from what remained. Speech recognition, the "
        "separation of voices, the tracking of people and the decisions about who was who were made once over the whole "
        "recording and held in every segment."
    )


def signals_placed(config) -> dict[str, int]:
    """How the files of the signals table came onto the recordings' clocks, counted over the project."""
    from macaw.exceptions import MacawError
    from macaw.media.align import MANUAL, UNALIGNED
    from macaw.signals.align import FOLLOWS, IMU, MARKERS, drift_corrected, signal_offsets
    from macaw.signals.read import load_info
    from macaw.signals.table import read_signals

    counts = {"files": 0, "xdf": 0, "imu": 0, "markers": 0, "drift": 0, "imu_drift": 0, "checked": 0, "follows": 0, "unmasked": 0,
              "kept": 0, "manual": 0, "unaligned": 0}
    try:
        listed = read_signals(config)
    except MacawError:   # a table with a mistake is reported by the step that reads it
        return counts
    for recording_id in sorted(set(listed) & set(_recordings(config))):
        found = signal_offsets(config, recording_id)
        for item in listed[recording_id]:
            result = found.get(item.key)
            counts["files"] += 1
            counts["xdf"] += item.clock.startswith("xdf ")
            if result is None or result.method == UNALIGNED:
                counts["unaligned"] += 1
            elif result.method == MANUAL:
                counts["manual"] += 1
            elif result.method == FOLLOWS:
                counts["follows"] += 1
                try:
                    counts["unmasked"] += not load_info(config, recording_id, item).get("coherence", {}).get("masked_cone", True)
                except FileNotFoundError:
                    pass
            elif result.method in (IMU, MARKERS):
                counts["imu" if result.method == IMU else "markers"] += 1
                counts["kept"] += bool(result.accepted)
                counts["drift"] += result.method == MARKERS and drift_corrected(result)
                counts["imu_drift"] += result.method == IMU and drift_corrected(result)
                counts["checked"] += result.cross_check_s is not None
    return counts


def _signals(placed: dict[str, int]) -> str:
    from macaw.signals.imu import GRID_HZ, SLOPE_S

    def share(count: int) -> str:
        return "each" if count == placed["files"] else _count(count)

    text = "Signals recorded alongside, such as fNIRS, were placed on each recording's clock and not otherwise processed."
    if placed["xdf"]:
        text += (
            f" {_count(placed['xdf']).capitalize() if placed['xdf'] > 1 else 'One'} of the signal files "
            f"{'were streams' if placed['xdf'] > 1 else 'was a stream'} of Lab Streaming Layer recordings (XDF), read with "
            "pyxdf, which brings every stream onto the recording computer's clock; the streams of one recording shared that "
            "clock and were placed together."
        )
    if placed["markers"]:
        text += (
            f" For {share(placed['markers'])} of the {_count(placed['files'])} signal files, a person marked on the video the "
            "moments of events that the recording software had marked in the file, under the same names, and the file was "
            "placed at the mean offset of these pairs"
        )
        text += (f", or, for {_count(placed['drift'])} files whose pairs showed the two clocks drifting apart, along a line "
                 "fitted to them." if placed["drift"] else ".")
        if placed["checked"]:
            text += (f" For {_count(placed['checked'])} of them the offset was compared with the one found from a gyroscope "
                     "worn on the head.")
    speeds = (
        f"the turning speed of the participant's head on the video, the slope of the face's angles (or of the head's tilt "
        f"from the body points) over {SLOPE_S:g} s, was cross-correlated at {GRID_HZ:g} Hz with the turning speed from the "
        "gyroscope worn on the head"
    )
    if placed["imu"]:
        text += (
            f" For {share(placed['imu'])} of the {_count(placed['files'])} signal files, {speeds}, and the file was placed at "
            "the correlation peak, refined between grid steps; the match was repeated in stretches of the recording to check "
            "that they found the same offset"
            + (f", and {_count(placed['imu_drift'])} files whose stretches showed the two clocks drifting apart were placed along "
               "a line fitted to the stretches" if placed.get("imu_drift") else "")
            + ". A participant's other files took the same clock where they had no events of their own paired."
        )
    elif placed["checked"]:
        text += f" In that comparison {speeds}, and the correlation peak gave the offset."
    if placed["follows"]:
        text += (
            f" {_count(placed['follows']).capitalize() if placed['follows'] > 1 else 'One'} series of the wavelet coherence between "
            "participants, computed by nirspipe, "
            f"{'were' if placed['follows'] > 1 else 'was'} averaged at each moment over the frequency band nirspipe analysed, "
            + ("leaving out the cells it leaves out (inside the cone of influence and in excluded stretches), "
               if not placed.get("unmasked") else
               f"leaving out the cells in excluded stretches, and for {placed['unmasked']} of them none inside the cone of "
               "influence, as nirspipe was asked, ")
            + "and placed on the clock of a participant's file it was computed from."
        )
    if placed["kept"]:
        text += f" A person checked and kept {_count(placed['kept'])} of these offsets."
    if placed["manual"]:
        text += f" {_count(placed['manual']).capitalize()} offsets were set by hand on the video."
    if placed["unaligned"]:
        text += f" {_count(placed['unaligned']).capitalize()} files were not placed and were left out."
    return text


def _corrected(corrected: int, transcribed: int) -> str:
    which = "each recording" if corrected == transcribed else f"{corrected} of the {transcribed} recordings"
    return (
        f"For {which}, the recognised transcript was then corrected by hand, and the corrected transcript, which times "
        "each utterance but not each word, replaced it in every step that followed."
    )


def _short(short: int, kept: int) -> str:
    were = "was" if short == 1 else "were"
    return f"{_count(short).capitalize()} of the {_count(kept)} recordings {were} shorter than the part to be kept and {were} analysed whole."


def _cut(found: dict, config, rated: bool, followed: bool = False, diarizer: str | None = None) -> str:
    """diarizer: the backend that told the voices on a shared microphone apart, if any did."""
    seconds, of = found["cut_s"], found["recordings"]
    where = ("In the recording" if of == 1 else "In each recording") if len(seconds) == of else f"In {_count(len(seconds))} of the {_count(of)} recordings"
    amount = _seconds(round(sum(seconds), 1))
    if len(seconds) > 1:
        amount += f" in all, {min(seconds):.1f} to {max(seconds):.1f} s per recording"
    marked = f" marked {_listed(sorted(found['names']))}" if found["names"] else ""
    text = (
        f"{where}, stretches{marked} were cut out of the analysis by hand ({amount}): their sound was replaced by silence and "
        "their picture by black frames, the recording's clock unchanged, and the time cut out was treated as missing rather "
        "than as silence. Rates and shares were computed over the time kept, utterances within a cut were left out, and each "
        "part kept was treated as a recording of its own, so that no turn, pause, floor transfer or other sequence was formed "
        "across a cut."
    )
    if diarizer:
        keeps = _keeps_longest(diarizer)
        text += (
            " The voices on the shared microphone were told apart on the whole of its sound"
            + (", so that cutting a stretch out did not change them, and" if keeps else ", including the stretches cut out, and")
            + " their turns within a cut were then left out; the voices kept were those that spoke longest outside the cuts"
            + ("." if keeps else ", the diarizer having been allowed one voice more than otherwise.")
        )
    if followed:
        text += " Each object followed was looked for again by name in each part kept in which it had no start."
    if rated:
        text += " Models rating whole recordings were given only the utterances and frames of the parts kept and told how many minutes were kept."
    return text


def _keeps_longest(diarizer: str) -> bool:
    from macaw.extractors import get_backend

    try:
        return bool(getattr(get_backend(DIARIZER_GROUP, diarizer), "keeps_longest", False))
    except Exception:   # a backend not installed here is described as one that does not
        return False


def _drifted(files: int, recordings: int, aligned: int) -> str:
    from macaw.media.align import AGREEMENT_TOLERANCE_S

    which = "each recording" if recordings == aligned else f"{recordings} of the {aligned} recordings"
    many = "file" if files == 1 else "files"
    return (
        f"Where a file's segment offsets moved along a straight line (r² of at least 0.5) by more than "
        f"{AGREEMENT_TOLERANCE_S * 1000:g} ms over its overlap with the reference ({_count(files)} {many}, in {which}), "
        "its clock was rescaled along that line: its audio was resampled with the SoX resampler and its video frame "
        "times were rescaled to match."
    )


def _converted(with_scale: int, recordings: int, units: str) -> str:
    from macaw.project.room import UNIT_NAMES

    which = "each recording" if with_scale == recordings else f"{with_scale} of the {recordings} recordings"
    return (
        f"For {which}, lengths in pixels were also converted to {UNIT_NAMES[units]}. The scale was the length of an object of "
        "known size divided by the distance between its two ends as marked by a person on a frame of the recording, or "
        "of a calibration clip filmed with the camera unmoved (the mean where it was marked more than once), or a number "
        "set by hand; where the object was filmed at each participant's place, each participant had their own. A scale "
        "holds only at the distance from the camera at which it was taken, and measures between two participants were "
        "converted only when both had the same scale."
    )


_MANY_VALUES = 3


def settings_by_recording(specs_by_recording: dict[str, dict[str, FeatureSpec]]) -> str:
    """For each step run under different settings in different recordings, each setting that differs with its value and
    recordings; empty when every recording ran the same. A setting with many values, such as a note per recording, is
    counted rather than listed."""
    from macaw.project.dictionary import flatten_settings

    found: dict[tuple[str, str, str], dict[str, set[str]]] = {}
    for rid, specs in specs_by_recording.items():
        for spec in specs.values():
            for key, value in flatten_settings(spec.params):
                found.setdefault((spec.extractor, spec.name, key), {}).setdefault(value, set()).add(rid)
    said: dict[str, dict[str, str]] = {}
    for (step, _, key), values in sorted(found.items()):
        if len(values) < 2:
            continue
        if len(values) > _MANY_VALUES:
            text = f"{key} took {len(values)} different values"
        else:
            parts = [f"{value} for {_listed(sorted(rids))}" for value, rids in sorted(values.items(), key=lambda item: sorted(item[1]))]
            text = f"{key} was " + ", ".join(parts[:-1]) + f", and {parts[-1]}"
        said.setdefault(step, {}).setdefault(key, text)
    if not said:
        return ""
    steps = "; ".join(f"for {step}, " + "; ".join(texts.values()) for step, texts in said.items())
    return f"Some recordings were processed under settings of their own: {steps}."


def render(sections: dict[str, list[str]], references: dict[str, dict]) -> tuple[str, list[str]]:
    used: list[str] = []

    def cite(match: re.Match) -> str:
        keys = match.group(1).split("; ")
        used.extend(key for key in keys if key not in used)
        return "(" + "; ".join(label(references[key]) for key in keys) + ")"

    lines = [
        "# Methods",
        "",
        f"Recordings were processed with pymacaw {__version__}. This text was generated from the feature manifest "
        "and the configuration of the run and describes only the steps that were run; it may be copied and edited freely.",
    ]
    for section, paragraphs in sections.items():
        lines += ["", f"## {section}", "", _CITATION.sub(cite, " ".join(paragraphs))]
    lines += ["", "## References"]
    for key in sorted(used, key=lambda key: label(references[key])):
        lines += ["", formatted(references[key])]
    return "\n".join(lines) + "\n", used


def _authors(entry: dict) -> list[str]:
    return [name.strip() for name in str(entry["author"]).split(" and ")]


def _initials(name: str) -> str:
    surname, _, given = name.partition(", ")
    parts = [".-".join(piece[0] for piece in word.split("-")) + "." for word in given.replace(".", " ").split()]
    return f"{surname}, {' '.join(parts)}" if parts else surname


def label(entry: dict) -> str:
    surnames = [name.split(",")[0] for name in _authors(entry)]
    if len(surnames) == 1:
        who = surnames[0]
    elif len(surnames) == 2:
        who = f"{surnames[0]} & {surnames[1]}"
    else:
        who = f"{surnames[0]} et al."
    return f"{who}, {entry.get('year', 'n.d.')}"


def formatted(entry: dict) -> str:
    names = [_initials(name) for name in _authors(entry)]
    who = names[0] if len(names) == 1 else ", ".join(names[:-1]) + ", & " + names[-1]
    version = f" (Version {entry['version']})" if entry.get("version") else ""
    parts = [f"{who} ({entry.get('year', 'n.d.')}).", str(entry["title"]).rstrip(".") + version + "."]
    venue = entry.get("journal") or entry.get("booktitle") or entry.get("howpublished") or entry.get("publisher")
    if venue:
        detail = str(venue)
        if "volume" in entry:
            detail += f", {entry['volume']}" + (f"({entry['number']})" if "number" in entry else "")
        if "pages" in entry:
            detail += f", {str(entry['pages']).replace('--', '-')}"
        parts.append(detail + ".")
    return " ".join(parts)


def to_bibtex(key: str, entry: dict) -> str:
    fields = [f"  {name} = {{{value}}}," for name, value in entry.items() if name != "type"]
    return f"@{entry['type']}{{{key},\n" + "\n".join(fields) + "\n}\n"


def _seconds(value: float) -> str:
    return f"{value:g} s"


def _count(value: int) -> str:
    return ("two", "three", "four", "five", "six", "seven", "eight", "nine")[value - 2] if 2 <= value <= 9 else str(value)


def _listed(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _prep(config, spec, names) -> str:
    segment, align = config.segment, config.align
    window = ""
    if segment.keep_last_s is not None:
        before = f"{_seconds(segment.task_end_s)}" if segment.task_end_s is not None else "the end of the recording"
        window = f" of the last {_seconds(segment.keep_last_s)} before {before}"
    elif segment.task_start_s is not None or segment.task_end_s is not None:
        window = f" from {_seconds(segment.task_start_s or 0.0)}"
        if segment.task_end_s is not None:
            window += f" to {_seconds(segment.task_end_s)}"
    heard = (
        "the shared microphone's sound, and that of each participant with a microphone of their own, was written to mono "
        f"{PREP_SAMPLE_RATE / 1000:g} kHz tracks" if _shared(config)
        else f"each participant's audio was written to a mono {PREP_SAMPLE_RATE / 1000:g} kHz track"
    )
    text = f"Media were probed and trimmed to the task window{window}, and {heard}."
    if len(config.setup.cameras) + len(config.setup.microphones) < 2:
        # one device has nothing to be aligned with
        return text
    if align.method == "gcc_phat":
        text += (
            " Devices were aligned by cross-correlating loudness envelopes over a search range of "
            f"±{align.search_window_s:g} s and refining the offset with the generalised cross-correlation with phase "
            "transform [knapp1976] within ±1 s"
        )
        text += {
            "always": "; every offset was checked by a person before use.",
            "flagged": "; every offset flagged as uncertain was checked by a person before use.",
        }.get(align.review, ".")
        if align.drift_check:
            text += f" Clock drift was estimated over {align.drift_segment_s:g} s segments."
    elif align.method == "manual":
        text += " Offsets between devices were set by hand."
    else:
        text += " Devices were treated as already synchronised."
    return text


def _video(config, spec, names) -> str:
    video = config.video
    worn = "".join(
        f" The camera {name} was worn on the head of the {camera.worn_by} and moved with it, so speeds, motion energy, head "
        f"turns and positions in its picture of the {', '.join(camera.people())} also carry that head's movement."
        for name, camera in sorted(config.setup.cameras.items()) if camera.worn_by and camera.people()
    )
    if not video.normalise:
        return "Videos were read as recorded, at their average frame rate." + worn
    rate = f"a constant {video.fps:g} frames per second" if video.fps else "a constant frame rate, the one it was recorded at"
    return (
        f"Before any video measure, each video was re-encoded once with FFmpeg as H.264 ({video.encoder}, quality "
        f"{video.quality}) at {rate}, upright, with square pixels and deinterlaced where needed, its first frame placed "
        "at the first audio sample of its file; video recorded in high dynamic range was tone-mapped to BT.709 with "
        "FFmpeg's tonemap filter (Möbius curve)." + worn
    )


def _backend(phrases: dict[str, str], spec: FeatureSpec, **extra) -> str:
    phrase = phrases.get(spec.backend, "the {name} {version} backend")
    if spec.backend_version in (None, "", "unknown", "not installed"):
        phrase = phrase.replace(" {version}", "")
    return phrase.format(name=spec.backend, version=spec.backend_version, **extra)


_PITCH = {
    "parselmouth": "Praat{praat} through Parselmouth {version} [{praat_key}; jadoul2018]",
    "librosa": "librosa {version} [mcfee2015]",
    "builtin": "pymacaw's built-in autocorrelation pitch tracker",
}


def _f0_range(prosody) -> str:
    text = f"between {prosody.f0_min_hz:g} and {prosody.f0_max_hz:g} Hz"
    if prosody.f0_range_by_role:
        ranges = "; ".join(f"{role} {low:g} to {high:g} Hz" for role, (low, high) in prosody.f0_range_by_role.items())
        text += f" ({ranges})"
    return text


def _frame(config, spec, names) -> str:
    measured = ["pitch", "intensity"] + (["harmonics-to-noise ratio"] if "hnr_db" in names else [])
    if "f1_hz" in names:
        measured.append("formants F1 to F4")
    gate = (
        " Praat's silence thresholds for pitch (3%) and harmonicity (10%) were taken relative to the 99.5th percentile of "
        "the track's 10 ms peak amplitudes, digital silence left out, rather than to its maximum, so that a single loud sound did not leave the rest "
        "of the track below them."
    ) if spec.backend == "parselmouth" else ""
    return (
        f"{_where_voiced(config)}, {_listed(measured)} were measured every "
        f"{config.prosody.frame_step_s * 1000:g} ms with {_backend(_PITCH, spec, praat=_praat_named(spec), praat_key=_praat_key(_praat_of(spec)[0]))}, searching pitch "
        f"{_f0_range(config.prosody)}.{gate} Intensity depends on the distance to the microphone and was only compared "
        "within a speaker."
    )


def _shared(config) -> bool:
    return config.text.diarization == SHARED_MODE


_OWN_WORDS = (
    "within the stretches of their own transcribed words (words less than 0.5 s apart joined, and a whole line where the "
    "recogniser gave no word times), so that another participant's voice leaking into the microphone was not measured as theirs"
)


def _where_voiced(config) -> str:
    if _shared(config):
        return (f"On each participant's own track {_OWN_WORDS}, or, for a participant heard only on the shared microphone, "
                "within the stretches where their voice was the only one")
    return f"On each participant's own track {_OWN_WORDS}"


def _praat_named(spec: FeatureSpec) -> str:
    version = _praat_of(spec)[0]
    return f" {version}" if version else ""


def _voice_report(config, spec, names) -> str:
    return (
        f"For every turn, a voice report was computed with Praat{_praat_named(spec)} through Parselmouth "
        f"{spec.backend_version} [{_praat_key(_praat_of(spec)[0])}; jadoul2018]: pitch mean, median, standard deviation, minimum, maximum, "
        "interquartile range, range in semitones and least-squares slope in semitones per second; the voiced fraction; "
        "the mean intensity, averaged as energy; "
        "five jitter measures (local, local absolute, RAP, PPQ5, DDP) and six shimmer measures (local, local dB, APQ3, "
        "APQ5, APQ11, DDA) with Praat's standard settings (periods 0.1 to 20 ms, period factor 1.3, amplitude factor "
        "1.6); the mean harmonics-to-noise ratio; and smoothed cepstral peak prominence [hillenbrand1996] with a "
        "least-squares straight trend line. Praat's silence thresholds for pitch (3%) and harmonicity (10%) were taken "
        "relative to the 99.5th percentile of the whole track's 10 ms peak amplitudes, digital silence left out, rather than to the turn's maximum."
        + f" On a participant's own track, the parts of a turn {_OWN_WORDS} were measured, joined end to end."
        + (" For a participant heard only on the shared microphone, the stretches of a turn where their voice was the "
           "only one were measured, joined end to end." if _shared(config) else "")
    )


def _turn_pairs(config, spec, names) -> str:
    return (
        "At each change of speaker, these turn measures and the speech rate (words per second) of the turn handed over "
        "were set beside those of the turn that took the floor, so that convergence between speakers can be measured."
    )


def _standard_sets(config, spec, names) -> str:
    known = {
        "egemaps": "the extended Geneva Minimalistic Acoustic Parameter Set (eGeMAPS v02) [eyben2016]",
        "compare": "the ComParE 2016 feature set [schuller2016]",
    }
    chosen = [known[prefix] for prefix in sorted({name.split("_", 1)[0] for name in names}) if prefix in known]
    return (
        f"For every turn, {_listed(chosen)} {'was' if len(chosen) == 1 else 'were'} extracted "
        + f"from the parts of the turn on the speaker's own track {_OWN_WORDS}, joined end to end, "
        + ("or, for a participant heard only on the shared microphone, from the stretches of the turn where their voice "
           "alone was heard, joined end to end, " if _shared(config) else "")
        + f"with openSMILE {spec.backend_version} [eyben2010]."
    )


_ASR = {
    "whisperx": "WhisperX {version} [bain2023] with the Whisper {model} model [radford2023]",
    "faster_whisper": "faster-whisper {version}, a reimplementation of Whisper [radford2023], with the {model} model",
    "qwen3": (
        "Qwen3-ASR [shi2026] with the {model} model through transformers {version}, given the speech the Silero voice activity "
        "detector found joined into unbroken pieces of at most 30 s, and with word times from Qwen3-ForcedAligner "
        "(Qwen/Qwen3-ForcedAligner-0.6B-hf); each piece was cut into utterances after every full stop, question mark or exclamation mark"
    ),
}
_QWEN3_UNTIMED = (
    "Qwen3-ASR [shi2026] with the {model} model through transformers {version}, without word times, each stretch of speech "
    "the Silero voice activity detector found (of at most 30 s) being recognised as one utterance"
)


_DIARIZER = {
    "pyannote": "pyannote.audio {version} [bredin2023] using the {model} pipeline",
    "nemotron": "Nemotron 3 Diarization [medennikov2026] with the {model} model through transformers {version}",
}


def _diarize(config, spec, names) -> str:
    if "n_voices_found" not in names:
        return ""
    extra = spec.params.get("extra_voices", 0)
    others = (
        "Speech in any other voice was transcribed as one further speaker, who took turns and was a state of its own in "
        "the turn-taking measures, but was left out of the participants' language and voice measures. "
    )
    if spec.backend == "pyannote":
        speakers = (
            f"allowing up to {extra} voice{'s' if extra > 1 else ''} besides the participants'. " + others
            if extra else "with the number of speakers set to the number of participants. "
        )
    else:
        kept = f"as many voices as there were participants and up to {extra} more" if extra else "as many voices as there were participants"
        speakers = f"which counts the voices itself; {kept} were kept, those that spoke longest. " + (others if extra else "")
    return (
        f"The shared microphone was diarized with {_backend(_DIARIZER, spec, model=spec.params.get('model'))}, "
        + speakers + _VOICE_NAMING[config.text.voice_review].format(faces=_naming_signal(config))
        + _voice_hints(config)
        + ("" if extra else _further_voice(config)) + _mixed_voices(config)
    )


def _further_voice(config) -> str:
    from macaw.extractors.audio.content.diarization import _FURTHER_MIN_S

    then = (
        "this was noted in the quality report." if config.text.voice_review == "skip" else
        "the recording was held until a researcher had listened to it and cut that part of the recording out, kept it as a "
        "further speaker, or confirmed that no one else spoke."
    )
    return (
        " One voice more than the participants was also looked for in each recording; where it held at least "
        f"{_FURTHER_MIN_S:g} s of speech, {then}"
    )


def _recordings(config) -> list[str]:
    from macaw.exceptions import MacawError
    from macaw.execution.runner import resolve_recordings

    try:
        return resolve_recordings(config, None)
    except MacawError:   # described from a manifest alone, with no recordings to read
        return []


def lines_reassigned(config) -> tuple[int, int, int, set[str]]:
    """(recordings whose voices a person found mixed, lines given to another speaker there, those changed without listening,
    what those were changed on: the faces or mouth movement)."""
    from macaw.extractors.audio.content.diarization import line_changes, read_line_speakers, voices_mixed
    from macaw.extractors.audio.content.line_speakers import MOUTH, SUGGESTION

    mixed = changed = unheard = 0
    kinds: set[str] = set()
    for rid in _recordings(config):
        if not voices_mixed(config, rid):
            continue
        changes = line_changes(config, rid)
        mixed += 1
        changed += len(changes)
        here = sum(change.get("by") == SUGGESTION for change in changes)
        unheard += here
        if here:
            kinds.add((read_line_speakers(config, rid) or {}).get("evidence", MOUTH))
    return mixed, changed, unheard, kinds


def _naming_signal(config) -> str:
    """What a voice was matched to where no microphone of a participant's own said: their face speaking, where face.speaking ran."""
    from macaw.project.layout import layout_for

    layout = layout_for(config, create=False)
    ran = any((layout.long_table_path(rid) / "face.speaking.parquet").exists() for rid in _recordings(config))
    return "how much their face was the one speaking" if ran else "their mouth movement"


def _mixed_voices(config) -> str:
    from macaw.extractors.audio.content.line_speakers import _SPEAKING_ONE_FACE_S, _SPEAKING_SURE, _SURE_MIN_S, FACES, MOUTH

    mixed, changed, unheard, kinds = lines_reassigned(config)
    if not mixed:
        return ""
    rules = {
        MOUTH: (
            f"from mouth movement, only lines of at least {_SURE_MIN_S:g} s during which both participants' mouths were read, where "
            "the suggested speaker's mouth moved more and the other's less than on their other lines"
        ),
        FACES: (
            "from the faces, lines in which the suggested speaker's face scored as speaking and the other's as not, by at least "
            f"{_SPEAKING_SURE:g} between them, or, where only the face of the participant whose voice held the line was seen, lines of "
            f"at least {_SPEAKING_ONE_FACE_S:g} s in which that face scored below -{_SPEAKING_SURE:g}"
        ),
    }
    by_mouth = f", {unheard} of them without listening, {'; and '.join(rules[kind] for kind in sorted(kinds))}" if unheard else ""
    return (
        f" In {mixed} recording{'s' if mixed > 1 else ''} a researcher found two participants within one voice. There every line "
        f"was shown with the voice it fell in for its speaker to be assigned; {changed} line{'s were' if changed != 1 else ' was'} "
        f"given to the other speaker{by_mouth}. A reassigned stretch counts as its new speaker's in the transcript, the "
        "turn-taking measures and the voice measures."
    )


def _voice_hints(config) -> str:
    from macaw.extractors.audio.content.speaker_id import PITCH_GAP_HZ

    identity = config.identity
    used = ["phrases set for this study as marking a speaker's role"] * bool(identity.voice_hints)
    used += [f"the expected order of the voices' median pitch, where they differed by at least {PITCH_GAP_HZ:g} Hz"] * bool(identity.pitch_order)
    return f" Suggested names also drew on {' and on '.join(used)}." if used else ""


_VOICE_NAMING = {
    "always": (
        "A researcher listened to clips of each voice found and named the participant it belonged to, shown a suggestion "
        "from the loudness of the participants' own microphones or {faces} where one could be made."
    ),
    "flagged": (
        "Each voice was named from the loudness of the participants' own microphones or {faces} where "
        "that decided every voice clearly (no evidence against a pairing, none paired only as the one left, and each "
        "signal following its voice at a z of at least 1.5 against shifted copies), and otherwise by a researcher who "
        "listened to clips of each voice."
    ),
    "skip": (
        "Each voice was named from the loudness of the participants' own microphones or {faces}; "
        "voices this could not decide were left out."
    ),
}


def _asr(config, spec, names) -> str:
    text_cfg = config.text
    language = f" in {text_cfg.language}" if text_cfg.language else ""
    phrases = _ASR if text_cfg.word_timestamps else {**_ASR, "qwen3": _QWEN3_UNTIMED}
    if text_cfg.diarization == SHARED_MODE:
        return (
            f"The shared microphone was transcribed{language} with {_backend(phrases, spec, model=spec.params.get('asr_model') or text_cfg.asr_model)}. "
            "Each word was given to the voice whose diarized turn it overlapped most, and consecutive words of one "
            "participant within a recogniser segment formed an utterance. A participant with a microphone of their own "
            "was transcribed from it instead, and an utterance on it lying mostly in the voice of a participant heard "
            "only on the shared microphone was removed as bleed."
        )
    return (
        f"Speech on each participant's own track was transcribed{language} with "
        f"{_backend(phrases, spec, model=spec.params.get('asr_model') or text_cfg.asr_model)}. After each microphone was normalised to its own level, the "
        "99th percentile of its 20-ms frame power where it was at least 6 dB louder than every other microphone (over the "
        "whole track where that held for less than 0.5 s), an "
        f"utterance more than {text_cfg.crosstalk_margin_db:g} dB louder on another participant's microphone was "
        "removed as cross-talk."
    )


def _text_features(config, spec, names) -> str:
    params = spec.params
    counted = "words"
    if params.get("first_use_words"):
        counted = "words from a researcher-supplied list"
    exclude = params.get("exclude_words", "none")
    left_out = ""
    if exclude == "english_stopwords":
        left_out = "English function words, fillers and backchannels"
    elif exclude != "none":
        left_out = "a researcher-supplied list of words"
    if left_out:
        counted += f", excluding {left_out},"
    text = (
        "Lexical measures were computed for each speaker on lower-cased English word tokens: mean length of utterance "
        f"in words, type-token ratio, unigram entropy, and, of the {counted} used by at least "
        f"{_count(params.get('first_use_min_speakers', 2))} speakers, the share the speaker said first. Each time the floor "
        "passed from one speaker to another, lexical overlap was taken as the share of the distinct words in the new turn "
        f"that the previous speaker had used in the turn just before{f', {left_out} left out' if left_out else ''}."
    )
    text += (
        " Utterances were split into sentences after each full stop, question mark or exclamation mark followed by a space, "
        "and the sentences ending in a question mark were counted per minute of the analysed part."
    )
    lists = sorted((params.get("word_lists") or {}).values())
    if lists:
        which = f"each of the researcher-supplied word lists {_listed(lists)}" if len(lists) > 1 else f"the researcher-supplied word list {lists[0]}"
        text += f" For {which}, the sentences holding at least one of its words or phrases were counted per minute."
    model = params.get("embedding_model")
    if model:
        text += (
            f" Each utterance was embedded with the {model} sentence-transformers model [reimers2019]. For each pair of "
            "speakers, the mean cosine similarity of one speaker's utterances to the utterance just before each by the other "
            "was taken as how closely the first followed on from the second."
        )
    return text


def _turns(config, spec, names) -> str:
    turns = config.turns
    if spec.params.get("talk_timed_by") == "voices":
        timed = (
            "On the shared microphone, when each person talked was taken from the speaker diarization that allows two voices at "
            "once rather than from the recognised words, which never overlap, so that talk over another speaker and vocal "
            "sounds without recognised words, such as laughter or murmurs of assent, were kept; stretches of a voice shorter "
            f"than {_seconds(turns.min_voice_s)} in which no word was recognised were taken for noise. Each recognised word was "
            "placed in the turn of its speaker that held it. "
        )
        return timed + (
            "Consecutive stretches of one speaker were merged into a turn when no one else spoke in between and the pause "
            f"was shorter than {_seconds(turns.max_gap_s)}. Stretches of at least {_seconds(turns.silence_min_s)} in which "
            "nobody spoke were counted as joint silences."
        )
    return (
        "Consecutive utterances of one speaker were merged into a turn when no one else spoke in between and the pause "
        f"was shorter than {_seconds(turns.max_gap_s)}. Stretches of at least {_seconds(turns.silence_min_s)} in which "
        "nobody spoke were counted as joint silences."
    )


def _transitions(config, spec, names) -> str:
    turns = config.turns
    return (
        "A turn that began and ended while another speaker went on talking was taken as an overlap within that speaker's "
        "turn, which leaves the floor where it was [heldner2010]: up to "
        f"{_seconds(turns.backchannel_max_s)} long it was counted as a backchannel, and longer as an attempt to take the "
        "floor. For each pair of adjacent turns that held the floor and were by different speakers, the floor transfer "
        "offset was the time from the end of one turn to the start of the next, positive for gaps and negative for overlaps "
        f"[heldner2010]. Transfers within {_seconds(turns.smooth_transfer_gap_s)} were counted as smooth; taking the floor "
        f"with an overlap longer than {_seconds(turns.interruption_overlap_s)} was counted as an interruption, and a shorter "
        "overlap after which the floor returned to the first speaker as a backchannel."
    )


def _entropy(config, spec, names) -> str:
    turns = config.turns
    text = (
        "Turn-taking entropies were the entropy of the split of floor time between speakers, the entropy of which "
        "speaker followed which and the entropy of the next speaker given the current one, the latter two with the "
        "Miller-Madow bias correction [miller1955], and the permutation entropy of the floor transfer offsets of order "
        f"{turns.permutation_entropy_order} [bandt2002]."
    )
    if turns.window_s:
        hop = f" every {_seconds(turns.window_hop_s or turns.window_s / 2.0)}"
        text += f" They were computed over the whole recording and in windows of {_seconds(turns.window_s)}{hop}."
    return text


def _layer_a(config, spec, names) -> str:
    coding = config.coding
    text = (
        f"Silences of at least {_seconds(coding.min_turn_internal_pause_s)} within a speaker's own turn were coded as "
        "turn-internal pauses."
    )
    if coding.backchannel_lexicon:
        text += (
            f" Turns shorter than {_seconds(coding.backchannel_max_s)} made only of words from a list of "
            f"{len(coding.backchannel_lexicon)} backchannel tokens, after which the floor returned, were coded as "
            "backchannels."
        )
    return text


def _shown(show, speaker: str = "the speaker letter") -> str:
    """What the model was given for each line, as a Methods phrase."""
    parts = [speaker, "the words"]
    if "timing" in show:
        parts += ["its start on the recording's clock and its length", "the pause or overlap before it"]
    voice = [term for item, term in (("pitch", "pitch"), ("loudness", "loudness"), ("rate", "speech rate")) if item in show]
    if voice:
        parts.append(f"its {_listed(voice)} relative to the median of that speaker's lines")
    shown = f"{speaker} and the words only" if len(parts) == 2 else ", ".join(parts[:-1]) + ", and " + parts[-1]
    if "frames" in show:
        shown += "; each unit to code came with three video frames near its start, middle and end, one unit per request"
    return shown


_ENTITY_WORDS = {"group_id": "group", "session_id": "session", "task": "task", "run": "run"}


def _prompt_extras(params: dict) -> str:
    """What else the prompt held: the researchers' note, examples people coded, reasons asked for, reasoning switched."""
    text = ""
    if params.get("notes"):
        note = params["notes"]
        text += f" The prompt also held this note from the researchers: \"{note}\"" + ("" if note[-1] in ".!?" else ".")
    for entity, values in (params.get("notes_by") or {}).items():
        lead = " After it came" if text else " The prompt also held"
        listed = "; ".join(f"\"{said}\" for {value}" if said else f"none for {value}" for value, said in values.items())
        text += f"{lead} a note from the researchers for the recording's {_ENTITY_WORDS.get(entity, entity)}: {listed}."
    if params.get("n_examples"):
        text += (
            f" It showed {_count(params['n_examples'])} units people had coded in other recordings as examples, "
            "none from the recording being coded."
        )
    if params.get("reasons"):
        text += " The model was asked to name in a few words what each code rested on."
    if params.get("think") is not None:
        text += f" The model's reasoning before answering was turned {'on' if params['think'] else 'off'}."
    if params.get("concurrency", 1) > 1:
        text += (
            f" Requests were sent {_count(params['concurrency'])} at a time, so the server may have answered them in batches "
            "and the seeds do not fix the answers word for word."
        )
    return text


def _judge(config, spec, names) -> str:
    params = spec.params
    if params.get("judge"):
        return _judge_version(config, params, spec)
    model = spec.backend_version or params.get("model")
    given = "only the names of the codes" if params.get("names_only") else "the codebook's definitions and examples"
    text = (
        f"Each {params.get('codebook_unit', 'unit')} was coded with the codebook \"{params.get('codebook')}\" by the language model "
        f"{model} ({params.get('provider')}), given {given} and the "
        f"{params.get('context_units')} preceding lines as context. For each line the model was given "
        f"{_shown(params.get('show', ['timing']))}."
    ) + _prompt_extras(params)
    coded = params.get("coded_roles") or []
    if coded:
        text += f" Only the units of the {_listed(coded)} were coded; the others' lines were shown in place as context."
    if others_take_turns(config):
        text += " Lines in other voices were shown in place as context and not coded."
    samples = params.get("n_samples", 1)
    if samples > 1:
        text += (
            f" Each unit was coded {_count(samples)} times at temperature {params.get('temperature')}; the label is the "
            f"majority answer and its share the confidence. Units below {params.get('review_threshold')}, ties and units "
            "the model could not code were reviewed by a person."
        )
    drawn = config.coding.llm.review_random
    if drawn:
        text += (
            f" Besides those, {_count(drawn)} units per recording that the model was sure of were drawn at random for a person "
            "to check, to estimate how often its sure answers were wrong."
        )
    return text


def _rating(config, spec, names) -> str:
    params = spec.params
    model = spec.backend_version or params.get("model")
    parts = params.get("segments") or []
    what = f"the segments {_listed(parts)} of each recording one by one" if parts else "each recording as a whole"
    given = (
        "only each scale's name, the person it rates and its range" if params.get("names_only")
        else "each scale's name, the person it rates, its range, and its definition, anchors and rules as written"
    )
    alone = params.get("transcript") == NO_TRANSCRIPT
    transcript = (
        f"for each scale only the lines of the transcript that overlapped the stretches marked for that scale and recording in "
        f"\"{params['excerpts']}\", whole and in time order, scales with no marked stretch in a recording not being rated, with,"
        if params.get("excerpts") else "the whole transcript in time order with,"
    )
    if alone:
        marked = (
            f"only frames of the video taken within the stretches marked for each scale and recording in \"{params['excerpts']}\", "
            "scales with no frame in a recording's marked stretches not being rated"
            if params.get("excerpts") else "only frames of the video, in time order"
        )
        given_text = (
            f"{marked}, with no transcript and no sound; it was told that it could neither hear the recording nor read what was "
            "said and should not guess what anyone said."
        )
    else:
        given_text = f"{transcript} for each line, {_shown(params.get('show', []), speaker='the role of the person speaking')}."
    text = (
        f"In a rating named {params['rating']}, the language model {model} ({params.get('provider')}) rated {what} on the "
        f"{params.get('n_scales')} scales of \"{params.get('scales')}\", one scale per request. It was given {given}, and "
        f"{given_text}"
    )
    if params.get("examples"):
        reasons = params.get("n_examples_with_reasons", 0)
        text += (
            f" After each scale's definition it was shown the examples of that scale in \"{params['examples']}\", "
            f"{params.get('n_examples')} in all, parts of other conversations rated by people, each with their score"
            + (f" and, for {reasons} of them, their reason." if reasons else ".")
        )
    samples = params.get("n_samples", 1)
    if samples > 1:
        text += (
            f" Each scale was asked {_count(samples)} times at temperature {params.get('temperature')}; the score is the median of "
            "the answers that gave a whole number in the scale's range."
        )
    else:
        text += f" Each scale was asked once at temperature {params.get('temperature')}."
    if params.get("transcript") == "recognised":
        text += (
            " The transcript was the speech recogniser's as it stood before a person corrected it, and only recordings with a "
            "corrected transcript were rated."
        )
    frames = params.get("frames")
    if frames:
        crop = frames.get("crop")
        cut = (
            "cropped to one box per recording around the bodies of the people named on the camera over the part rated, with "
            "the outermost 2% at each edge left out and widened by "
            f"{frames.get('margin', 0) * 100:g}% on each side (the whole picture where no one had been named on the camera)"
            if crop == "people" else "uncropped" if crop == "whole" else "cropped to a box given by hand"
        )
        side = frames.get("long_side")
        size = f"scaled down to at most {side} pixels on the longer side" if side else "at the camera's own resolution"
        start = "each marked stretch" if params.get("excerpts") else "each part rated"
        if alone:
            text += (
                f" The frames were taken one every {frames.get('every_s'):g} s from the start of {start}, {cut} and {size}, and each "
                "followed a line giving its time on the recording's clock."
            )
        else:
            text += (
                f" Between the lines it was shown frames of the video, one every {frames.get('every_s'):g} s from the start of {start}, "
                f"{cut} and {size}; each frame followed a line giving "
                "its time on the recording's clock, and the lines after it started before the next frame."
            )
        text += (
            " Where at least two people had been named on the camera, the instructions said who was where in the frames, left to "
            "right by the median horizontal centre of each person's body over the part rated, unless two of them were never "
            "seen together or were the other way round in more than 5% of the frames both were in."
        )
        if frames.get("keep") == "people":
            text += (
                " In each frame everything but the people named on the camera was painted mid-grey, and the instructions said so. "
                f"Each person's outline was found in that frame by {frames.get('keep_model')}, given the box round the joints the pose "
                f"model placed on them, widened by {frames.get('keep_widen', 0) * 100:g}% on each side, and those joints as points on "
                "the person, and grown by 1% of the person's height; where the outline left out half of the joints or more, the "
                "widened box was kept instead. A person without joints in the frame was outlined from the nearest frame within 1 s "
                "that had them, and otherwise kept by the box round their body over the part rated, as the crop takes it."
            )
        if frames.get("from"):
            text += (
                f" As a control for what the frames showed, each recording listed in \"{frames['from']}\" was shown instead the frames "
                "of the other recording the table paired it with: as many, as far apart and as far from the start of the same part "
                "of that recording, taken again from its start where that part was shorter, cut in the same way on that recording's own camera, and "
                "labelled with the rated recording's times."
            )
    text += _prompt_extras({key: value for key, value in params.items() if key != "reasons"})
    if params.get("evidence") and alone:
        text += (
            " The frames were numbered, and before each score the model was asked to list the frames the score rested on, each "
            "with a few words on what it showed, to rate only from the frames and to cite only the frames given. Each cited frame "
            "was checked to have been shown and to come with words on what it showed, whoever it showed, and frames given the same "
            "words as another frame in the same answer were counted; a line cited, though no transcript was shown, counted as a "
            "failed check; answers that failed a check kept their scores, and the failures were counted."
        )
    elif params.get("evidence") and frames:
        text += (
            " The lines of the transcript and the frames were numbered, and before each score the model was asked to list the "
            "lines and frames the score rested on, each line with a few words copied from it and each frame with a few words on "
            "what it showed, to rate only from the transcript and the frames and to cite only the lines and frames given. Each "
            "cited line was checked to exist, to have been said by the person rated where a scale rated one person, and to hold "
            "the copied words once case and punctuation were set aside, with words running on into the line before or after "
            "counted apart; each cited frame was checked to have been shown and to come with words on what it showed, whoever it "
            "showed, and frames given the same words as another frame in the same answer were counted; answers that failed a "
            "check kept their scores, and the failures were counted."
        )
    elif params.get("evidence"):
        text += (
            " The lines of the transcript were numbered, and before each score the model was asked to list the lines the score "
            "rested on, each with a few words copied from it, to rate only from the transcript and to cite only the lines given. "
            "Each cited line was checked to exist, to have been said by the person rated where a scale rated one person, and to "
            "hold the copied words once case and punctuation were set aside, with words running on into the line before or after "
            "counted apart; answers that failed a check kept their scores, and the failures were counted."
        )
    if params.get("reasons"):
        text += " The model was asked to name in a few words what each score rested on, after the score."
    return text


_VERSION_TERMS = {
    "temperature": "temperature", "n_samples": "answers per unit", "context_units": "earlier lines as context",
    "batch_size": "units per request", "allow_abstain": "may answer that it cannot tell", "coded_roles": "people coded",
}


def _judge_version(config, params: dict, spec) -> str:
    model = spec.backend_version or params.get("model")
    names = " (code names only)" if params.get("names_only") else ""
    text = (
        f"For comparison, the same units were also coded in a version named {params['judge']}, with the codebook "
        f"\"{params.get('codebook')}\"{names} and the language model {model} ({params.get('provider')}), given for each line "
        f"{_shown(params.get('show', ['timing']))}"
    )
    base = config.coding.llm
    # with frames one unit per request is already said
    framed = "frames" in params.get("show", [])
    others = [
        f"{term} {_setting(params.get(key))}"
        for key, term in _VERSION_TERMS.items()
        if key in params and params[key] != getattr(base, key) and not (framed and key == "batch_size")
    ]
    own = config.coding.judges.get(params["judge"])
    changed = {
        "notes": params.get("notes") != base.notes.strip(),
        "notes_by": own is not None and own.notes_by is not None,
        "n_examples": own is not None and own.examples is not None,
        "reasons": params.get("reasons") != base.reasons,
        "think": params.get("think") != base.think,
        "concurrency": True,
    }
    extras = _prompt_extras({key: value for key, value in params.items() if changed.get(key)})
    # the version is said by what it changes, so a note it leaves out is said too
    left_out = ["the researchers' note"] if changed["notes"] and not params.get("notes") else []
    if changed["notes_by"] and not params.get("notes_by") and base.notes_by:
        left_out.append("the note for the recording's " + " and ".join(_ENTITY_WORDS.get(entity, entity) for entity in base.notes_by))
    if left_out:
        extras += f" Its prompt left out {' and '.join(left_out)}."
    return text + (f" ({'; '.join(others)})." if others else ".") + extras


def _setting(value) -> str:
    if isinstance(value, list):
        return ", ".join(map(str, value)) or "everyone"
    return str(value)


_POSE = {
    "mediapipe": "MediaPipe Pose Landmarker {version}{model} [bazarevsky2020; lugaresi2019]",
    "yolo": "Ultralytics {family}{model} [{key}], run with the ultralytics package {version} and ByteTrack tracking [zhang2022]",
    "vitpose": (
        "ViTPose+{model} [xu2022] through transformers {version}, on the people the RT-DETR detector "
        "(rtdetr_r50vd_coco_o365) found [zhao2023]"
    ),
}


# the YOLO generations Ultralytics asks to be cited each by its own entry, known by the weights' file name
_YOLO = (("yolov8", "YOLOv8", "jocher_yolov8"), ("yolo11", "YOLO11", "jocher_yolo11"), ("yolo26", "YOLO26", "jocher2026"))


def _yolo_family(model) -> tuple[str, str]:
    name = Path(str(model)).name.lower() if model else ""
    return next(((label, key) for prefix, label, key in _YOLO if name.startswith(prefix)), ("YOLO", "jocher_ultralytics"))


def _detect(config, spec, names) -> str:
    from macaw.extractors import get_backend
    from macaw.extractors.video.pose.backends import BACKEND_GROUP

    pose = config.pose
    # the weights the step ran, as it wrote them down; the project's settings may have changed since
    chosen = spec.params.get("model") or pose.model or (getattr(get_backend(BACKEND_GROUP, spec.backend), "default_model", None) if spec.backend else None)
    model = f" ({Path(chosen).name})" if chosen else ""
    family, key = _yolo_family(chosen)
    sized = f" at an input size of {pose.input_size} px" if spec.backend and get_backend(BACKEND_GROUP, spec.backend).takes_input_size else ""
    return (
        f"Body keypoints were detected in every video frame of the task window with {_backend(_POSE, spec, model=model, family=family, key=key)}"
        f"{sized} and mapped to the 17 COCO joints; joints below a confidence of "
        f"{pose.min_confidence:g} and coordinates outside the frame were set to missing{_own_cuts(pose)}."
    )


def _own_cuts(pose) -> str:
    if not pose.min_confidence_by_role:
        return ""
    cuts = ", ".join(f"{cut:g} for the {role}" for role, cut in pose.min_confidence_by_role.items())
    return f"; once each participant had been identified, their joints were kept from a confidence of {cuts} instead"


def _keypoints(config, spec, names) -> str:
    from macaw.extractors.video.pose.look_names import LOOK_FRAMES

    pose = config.pose
    text = (
        "Detections were linked into tracks. On each camera a researcher marked each participant on a video frame, and the "
        "tracks through the marked points were followed for the rest of the recording, a track that began near where a "
        "participant's had ended, at a similar size, being taken as the same participant; a camera filming one participant "
        "alone needed no mark while no one else was in view"
    )
    if pose.suggest_names:
        look = config.qc.look
        text += (
            ". Where no participant was marked, participants were matched to tracks by the correlation of head motion with "
            "their head motion on another camera, or with the voice activity on their own microphone"
        )
        if look.model and look.people:
            text += (
                f", or, where neither was available, by a vision-language model ({look.model}) that was shown each tracked "
                f"person on up to {LOOK_FRAMES} frames with a description of each participant's appearance; a track was named "
                "only when the model gave one participant on more than half of its frames and no other"
            )
        text += (
            "; on a camera filming one participant, the person most in view and largest was taken as that participant, and "
            "the assignment was held for a person when another person was in view at least half as long or the participant "
            "chosen was in fewer than half of the frames with anyone in view"
        )
    text += {
        "always": "; every assignment was checked by a person.",
        "flagged": (
            "; assignments in doubt, including any participant taken to have returned to the same place after more than "
            f"{_seconds(pose.rejoin_review_s)} out of view, were checked by a person."
        ),
    }.get(pose.review, ".")
    if pose.track_repair:
        text += f" Identity swaps between tracks across gaps of up to {_seconds(pose.track_repair_max_gap_s)} were repaired."
    if config.setup.ignore:
        text += (
            " Regions of the picture marked by a researcher as showing no participant, such as a mirror, were excluded: a track "
            "whose centre lay inside such a region in more than half of its frames was not assigned to anyone."
        )
    return text


def _kinematics(config, spec, names) -> str:
    return (
        f"Wrist speed, acceleration and jerk were estimated with a {_seconds(config.kinematics.smoothing_s)} "
        "Savitzky-Golay filter of polynomial order 3 [savitzky1964] within each unbroken run of detections, and upper-body "
        "speed as the mean speed, estimated the same way, of the head, shoulder, elbow and wrist points found in each frame. The distance "
        "between the wrists, head yaw and roll from the eyes and nose, postural openness, the distance between two "
        "people's shoulder midpoints and the overlap of their body outlines were also derived. All are measured in the "
        "image plane, in pixels or relative to body size, not in metric units."
    ) + _measures(config.kinematics.measures)


def _moving(config, spec, names) -> str:
    moving = config.kinematics.moving
    unit = spec.params.get("length_unit", "px")
    return (
        f"Stretches of hand movement were marked wherever a wrist moved faster than {moving.speed:g} {unit}/s, with stretches "
        f"less than {_seconds(moving.join_s)} apart joined and those shorter than {_seconds(moving.min_s)} left out, after "
        "[ripperda2020]. They mark that a hand moved, not that it gestured, and were offered to the coders as the places to "
        "look for gestures."
    )


def _moving_3d(config, spec, names) -> str:
    moving = config.kinematics.moving
    return (
        f"Stretches of hand movement were also marked from the wrists placed in 3D, wherever a wrist moved faster than "
        f"{moving.speed_3d:g} {config.project.units}/s, joined and shortened as above."
        if moving.speed is not None else
        f"Stretches of hand movement were marked from the wrists placed in 3D wherever a wrist moved faster than "
        f"{moving.speed_3d:g} {config.project.units}/s, with stretches less than {_seconds(moving.join_s)} apart joined and those "
        f"shorter than {_seconds(moving.min_s)} left out, after [ripperda2020]. They mark that a hand moved, not that it gestured, "
        "and were offered to the coders as the places to look for gestures."
    )


def _gestures(config, spec, names) -> str:
    gestures = config.kinematics.gestures
    unit = spec.unit.split("/")[0] if spec.unit and "/" in spec.unit else "px"
    still = (
        f"where both wrists and both elbows moved slower than {gestures.still_speed:g} {unit}/s, counted once per gesture"
        if gestures.holds == "both_hands"
        else f"where wrist and elbow both moved slower than {gestures.still_speed:g} {unit}/s"
    )
    return (
        f"The kinematics of each gesture coded on the {gestures.tier} tier were measured from each wrist following "
        "[trujillo2019]: peak speed; submovements, the speed peaks rising at least "
        f"{gestures.peak_prominence:g} {unit}/s above their surroundings; holds between the first and last submovement, "
        f"{still}; the area the wrist's path covered; the highest level it reached relative to the body; the outermost "
        "and most used gesture space [mcneill1992]; and how many of the eight cells of the periphery around the centre "
        "space it entered. Rhythm was the standard deviation of the intervals between submovements [pouw2021]. Speeds "
        f"were estimated with a {_seconds(config.kinematics.smoothing_s)} Savitzky-Golay filter [savitzky1964] and "
        "are in image units. Gesture spaces were drawn in the image plane, which follows the body only while a person "
        "faces the camera or has their back to it."
    )


def _gestures_3d(config, spec, names) -> str:
    gestures = config.kinematics.gestures
    still = "both wrists and both elbows" if gestures.holds == "both_hands" else "wrist and elbow"
    return (
        f"The same measures of each coded gesture were also taken from the wrists placed in 3D, with speeds in {config.project.units}/s, "
        f"submovements rising at least {gestures.peak_prominence_3d:g} {config.project.units}/s above their surroundings and holds where {still} "
        f"moved slower than {gestures.still_speed_3d:g} {config.project.units}/s. The area, the levels and the gesture spaces were taken in each "
        "person's own frontal plane, set by their hips and shoulders, so that they do not depend on where the cameras stood."
    )


def _placed_3d(config) -> str:
    from macaw.extractors.video.pose.depth import depth_cameras
    from macaw.extractors.video.pose.triangulate import DEPTH_STEP, ONE_CAMERA_STEP, three_d_step

    if three_d_step(config) == ONE_CAMERA_STEP:
        return _one_camera(config)
    if three_d_step(config) == DEPTH_STEP:
        cameras = ", ".join(depth_cameras(config))
        return (
            f"Each person's keypoints were placed in 3D from the depth camera their body was filmed by ({cameras}): the depth "
            "image was carried into the colour camera's view with the camera's own calibration, and each keypoint was placed "
            "on the nearest surface within a few pixels of it, along the line of sight through it. The points therefore lie on "
            "the body's surface facing the camera rather than at the joint centres. Measures between two people were taken only for "
            "people placed from the same camera."
        )
    return _triangulated(config)


def _one_camera(config) -> str:
    from macaw.extractors.video.pose.one_camera import BUILT_IN
    from macaw.project.heights import read_heights

    model = (
        "Multi-HMR [baradel2024] fitting the Anny body model [bregier2026]" if config.pose3d.one_camera == BUILT_IN
        else f"a body model run by the study's own script {config.pose3d.one_camera}"
    )
    if config.pose3d.one_camera == BUILT_IN:
        model += f" (detection threshold {config.pose3d.one_camera_threshold:g})"
    sized = (
        "People whose standing height the study gave were then scaled to it, about the camera; the others kept the size of the "
        "body fitted to them." if read_heights(config) else "Each person kept the size of the body fitted to them."
    )
    return (
        f"Each person's keypoints were placed in 3D from the one camera their body was filmed by, with {model} to every person "
        "in each frame; the fitted body whose keypoints lay nearest a person's in the picture gave theirs, in that camera's frame. "
        f"One camera does not fix how large a person is, so distance from the camera rests on the fitted body's size. {sized} "
        "A body's size fitted from the picture alone is too large for a small child, who is then placed too far away. Measures "
        "between two people were taken only for people placed from the same camera."
    )


def _kinematics_3d(config, spec, names) -> str:
    return _placed_3d(config) + (
        f" In 3D, wrist speed, acceleration and jerk were estimated with a {_seconds(config.kinematics.smoothing_s)} "
        "Savitzky-Golay filter [savitzky1964], together with the distance between the wrists, between two people's shoulder "
        "midpoints and between the midpoints of their ears, the angle between where a person's head points, from the "
        "midpoint of the ears to the nose, and the direction to the other person's head, and the angle between where their "
        "chest faces, square to the shoulder line and to the spine from the hip midpoint, and the direction to the other "
        "person's shoulder midpoint."
    ) + _measures_3d(config)


def _triangulated(config) -> str:
    from macaw.extractors.video.pose.cameras import read_setup
    from macaw.extractors.video.pose.triangulate import calibration_path

    pose3d = config.pose3d
    try:
        setup = read_setup(calibration_path(config), pose3d.units)
        cameras, made_here = f"{len(setup.cameras)} ", setup.metadata.get("made_by") == "macaw calibrate-cameras"
    except Exception:   # the calibration file moved since the run; the text stays true without the count
        cameras, made_here = "", False
    from macaw.project.room import CM_PER_UNIT

    units = config.project.units
    square = pose3d.board.in_mm(units).square_mm / 10 / CM_PER_UNIT[units]
    calibrated = (
        f"The cameras were calibrated from a ChArUco board [garrido2014] of {square:.3g} {units} squares filmed by all of "
        "them: each lens first from its own views [zhang2000], then every camera's place and lens together by bundle "
        "adjustment [triggs2000]."
        if made_here else "The cameras' calibration was supplied as a file."
    )
    return (
        f"Each person's keypoints were placed in 3D from the {cameras}calibrated cameras that saw them by weighted linear "
        f"triangulation of the undistorted points [hartley2003], leaving a camera out of a point while its view missed the "
        f"others' by more than {pose3d.max_reprojection_px:g} px; no point was placed where the remaining views still "
        f"missed each other by more, or where it fell behind a camera. {calibrated}"
    )


def _measures_3d(config) -> str:
    from macaw.extractors.video.pose.triangulate import below_3d_unit, measure_spec_3d, measures_3d

    measures = measures_3d(config)
    if not measures:
        return ""
    described = [f"{measure.name}_3d: {measure_spec_3d(measure)[0].rstrip('.')}" for measure in measures]
    text = " Measures defined for this study were also derived in 3D (" + "; ".join(described) + ")."
    return text + _below([(f"{measure.name}_3d", measure.below_3d, below_3d_unit(measure, config.project.units)) for measure in measures])


def _below(thresholds) -> str:
    """For each (feature, value, unit) with a value, that the time under it was counted."""
    named = [f"{feature} below {value:g}{f' {unit}' if unit else ''}" for feature, value, unit in thresholds if value is not None]
    if not named:
        return ""
    return (
        f" The share of the measured frames with {_listed(named)} was computed, and each unbroken stretch of such frames "
        "was kept as a coded interval."
    )


def _measures(measures) -> str:
    from macaw.extractors.video.pose.kinematics import measure_spec

    if not measures:
        return ""
    described = [f"{measure.name}: {measure_spec(measure)[0].rstrip('.')}" for measure in measures]
    thresholds = [(measure.name, measure.below, (measure_spec(measure)[1] or "").format(length="px")) for measure in measures]
    return " Measures defined for this study were also derived (" + "; ".join(described) + ")." + _below(thresholds)


def _mea(config, spec, names) -> str:
    motion = config.motion
    smoothing = f", smoothed over {_seconds(motion.smoothing_s)}" if motion.smoothing_s else ""
    return (
        "Motion energy was measured by frame differencing in a region drawn by hand around each participant "
        f"[ramseyer2011]: the share of the region's pixels whose grey level changed by more than {motion.threshold} "
        f"between consecutive frames{smoothing}. As the change between frames grows with the time between them, values "
        "were compared only between videos at the same frame rate."
    )


_FACE = {
    "pyfeat": "Py-Feat {version} [cheong2023] using its {model} models",
    "openface": "OpenFace {version} [baltrusaitis2018]",
    "mediapipe": "the MediaPipe Face Landmarker {version} [kartynnik2019; lugaresi2019]",
}
_FACE_NAMES = {"pyfeat": "Py-Feat", "openface": "OpenFace", "mediapipe": "MediaPipe"}
_FACE_CITED = {"pyfeat": "Py-Feat [cheong2023]", "openface": "OpenFace [baltrusaitis2018]", "mediapipe": "MediaPipe [kartynnik2019]"}


def _face(config, spec, names) -> str:
    from macaw.extractors.video.face.au import model_named

    model = spec.params.get("model") or model_named(spec.backend, config.face.model)
    measured = []
    if any(name.startswith("au") for name in names):
        # py-feat gives how likely each unit is present, not a FACS intensity
        measured.append("facial action unit scores (0 to 1)" if spec.backend == "pyfeat" else "facial action unit intensities")
    if any(name.startswith("face_yaw") for name in names):
        measured.append("head pose")
    if any(name.startswith("gaze_") for name in names):
        measured.append("gaze direction")
    text = (
        f"Faces were detected and {_listed(measured or ['landmarks'])} estimated with {_backend(_FACE, spec, model=model)}; "
        "each face was assigned to the person whose nose or eyes fell inside it."
    )
    if spec.backend == "openface" and "facial action unit intensities" in measured:
        text += " OpenFace's intensities (0 to 5) were divided by 5."
    if spec.backend == "pyfeat" and "gaze direction" in measured and model == "v1":
        text += " Gaze came from L2CS-Net [abdelrahman2023]."
    return text


def _au_check(config, spec, names) -> str:
    params = spec.params
    first = _FACE_NAMES.get(params.get("backend"), params.get("backend"))
    second = _FACE_NAMES.get(params.get("check_backend"), params.get("check_backend"))
    if params.get("check_backend") == params.get("backend"):
        checked = f"{second}'s {params.get('check_model')} models were run on the same faces"
        against = f"the {params.get('model')} models"
    else:
        checked = f"{_FACE_CITED.get(params.get('check_backend'), second)} was run on the same faces"
        against = first
    return (
        f"As a check on the action units, {checked} and each action unit's agreement with {against} was measured as "
        "the Spearman correlation of their 1 s means."
    )


def _movement(config, spec, names) -> str:
    from macaw.extractors.video.face import movement as m

    return (
        "From the face landmarks, mouth opening (the gap between the inner lips over the distance from the eyes to the "
        f"base of the nose) and its change per second, eye opening and blinks (eye opening below {m.CLOSED_SHARE:.0%} of its "
        f"median over {m.BASELINE_S:g} s for at most {m.MAX_BLINK_S:g} s, with the eye seen at {m.OPEN_SHARE:.0%} or more of "
        f"that median within {m.REOPEN_S:g} s before and after) were derived; eyes narrower than {config.face.blink_min_eye_px:g} px, "
        f"faces narrower than {m.MIN_FACE_WIDTH_SHARE:.0%} of the person's usual width, and heads turned more than {m.MAX_YAW_DEG:g}° "
        f"or tilted more than {m.MAX_PITCH_SHIFT_DEG:g}° from the person's usual pitch were not read."
    )


def _speaking(config, spec, names) -> str:
    return (
        "Whether each participant's face was the one speaking was scored 25 times a second with Light-ASD [liao2023], a model "
        "trained on AVA-ActiveSpeaker [roth2020] that reads the lips together with the sound, from a crop of the face placed by "
        "its landmarks and the sound of the shared microphone (or of the participant's own where there was none), as the mean "
        "over windows of 1 to 6 s; a score above 0 reads as speaking."
    )


def _eyes(config, spec, names) -> str:
    pupil = ", and the mean size of the pupil" if "eye_pupil" in names else ""
    return (
        f"Where each participant wearing an eye tracker looked was read from the tracker's export with the {spec.backend} eye "
        "reader. For each frame of the video of the camera worn on the participant's head, the point of gaze in that camera's "
        "picture was taken as the median of the samples that had one, in pixels, together with the share of samples that had "
        f"a point of gaze{pupil}. The export's times were taken to count from the first frame of that camera's video, which "
        "placed them on the recording's clock with the camera."
    )


def room_seated(config) -> bool:
    """Whether the room places some camera read for gaze and someone it is read for."""
    from macaw.project.room import seats

    return any(len(seats(config.setup.room, name)) > 1 for name, camera in config.setup.cameras.items() if camera.gaze)


def _gaze(config, spec, names) -> str:
    from macaw.extractors.video.gaze.heads import HEAD_SCALE

    settle = config.gaze.min_look_s
    things = spec.params.get("things") or []
    joint = (
        f"joint attention when two people looked at the same named object ({', '.join(things)}) at the same moment, and "
        "for each stretch of joint attention the person whose look at the object began first and the delay before the "
        "other joined were recorded. "
    ) if things else ""
    people = (
        f"mutual gaze was coded when two people looked at each other at the same moment{', and ' if joint else '. '}{joint}"
        + (
            f"A run of frames with one target lasting less than {settle:g} s took the target of the run before it (the first "
            "run, that of the run after), and each remaining run was kept as one coded interval"
            if settle > 0 else "Each run of frames with the same target was kept as one coded interval"
        )
    )
    if spec.backend == "angles":
        cfg = config.gaze
        signal = "gaze direction where the face model gave one and head pose elsewhere" if config.face.gaze else "head pose"
        where = (
            "the positions of the participants, the things looked at and the camera, measured in the room and entered as a "
            "layout of the setup, corrected by each participant's median offset on frames labelled by hand"
        ) if room_seated(config) else "frames labelled by hand"
        return (
            f"Gaze targets were inferred from {signal}: each participant was coded as looking at the target whose direction, "
            f"taken from {where}, lay nearest their own and within {cfg.tolerance_deg:g}°; a target with three or more "
            f"labelled frames took its direction from them; {people}."
        )
    model = spec.params.get("model") or ""
    text = (
        f"For each participant in each frame, the point they looked at was estimated with Gaze-LLE [ryan2025] ({model}"
        f"{', fine-tuned on ChildPlay [tafasca2023]' if model.endswith('childplay') else ''}) from the whole frame and a head "
        f"box drawn from the participant's pose keypoints ({HEAD_SCALE:g} times the spread of the face keypoints, or the "
        "shoulder width if larger). A participant was coded as looking at another while that point lay inside the other's "
        f"head box and the model's in-frame score was at least {spec.params.get('in_frame_cut', 0.5):g}; {people}."
    )
    if config.objects.names:
        text += (
            f" {_followed_things(config)} A gaze point on no head but inside an object's outline in the same frame was "
            "assigned to that object, the smallest first."
        )
    return text


def _touch(config, spec, names) -> str:
    return (
        f"{_followed_things(config)} For each participant, the distance from each wrist to each object's outline was measured "
        f"in the picture of the camera their body was measured on, 0 inside it, and a hand counted as on an object while its "
        f"wrist lay within {config.objects.touch_px:g} px of the outline. Read from the picture, this marks a hand over the "
        "object as the camera saw it, in front of or behind it as well as on it, not contact."
    )


def _position(config, spec, names) -> str:
    return (
        f"{_followed_things(config)} Frame by frame, whether each object was in view, the middle of its outline (the centroid) "
        "and the area the outline covered were recorded in the pixels of each camera's picture."
    )


def _with_object_models(by_extractor: dict[str, list[FeatureSpec]], config):
    """The settings with the finder and tracker the outlines came from, where SAM 3 gave way to the open ones."""
    used = (by_extractor.get("objects.position") or [None])[0]
    if used is None or "tracker" not in used.params:
        return config
    cfg = config.objects
    finder, tracker = used.params.get("finder", cfg.finder), used.params["tracker"]
    if (finder, tracker) == (cfg.finder, cfg.tracker):
        return config
    objects = cfg.model_copy(update={
        "finder": finder, "tracker": tracker,
        "finder_model": cfg.finder_model if finder == cfg.finder else None, "tracker_model": cfg.tracker_model if tracker == cfg.tracker else None,
    })
    return config.model_copy(update={"objects": objects})


def _followed_things(config) -> str:
    cfg = config.objects
    tracker = (
        f"the tracker of SAM 3 [carion2025] ({cfg.tracker_model or 'facebook/sam3'})" if cfg.tracker == "sam3"
        else f"SAM 2.1 [ravi2024] ({cfg.tracker_model or 'facebook/sam2.1-hiera-base-plus'})" if cfg.tracker == "sam2"
        else f"EdgeTAM [zhou2025] ({cfg.tracker_model or 'yonigozlan/EdgeTAM-hf'})" if cfg.tracker == "edgetam"
        else cfg.tracker
    )
    finder = (
        f"SAM 3 [carion2025] ({cfg.finder_model or 'facebook/sam3'})" if cfg.finder == "sam3"
        else f"LLMDet [fu2025] ({cfg.finder_model or 'iSEE-Laboratory/llmdet_base'}), an open-vocabulary detector built on Grounding DINO [liu2024]," if cfg.finder == "llmdet"
        else f"Grounding DINO [liu2024] ({cfg.finder_model or 'IDEA-Research/grounding-dino-tiny'})" if cfg.finder == "grounding_dino"
        else cfg.finder
    )
    looks = cfg.refind_after_s is not None or cfg.check_every_s is not None
    checked = {
        "always": "A person checked every starting point found by name" + (
            ", and every moment at which an object looked for by name again was moved or could have been more than one candidate "
            "box, whoever had given its start," if looks else "")
        + " before the outlines were used.",
        "flagged": (
            "A person checked the starting points in doubt: more than one candidate box in the starting frame, or the object "
            "in view in fewer than half of the frames after it" + (
                "; and, whoever had given its start, the moments at which an object looked for by name again could have been "
                "more than one candidate box" if looks else "") + "."
        ),
        "skip": "The starting points found by name" + (" and the moments objects looked for by name again were moved" if looks else "")
        + " were used without a person checking them.",
    }[cfg.review]
    again = ""
    if cfg.refind_after_s is not None:
        again += (
            f" An object out of view for {cfg.refind_after_s:g} s was looked for again by name, every {cfg.refind_after_s:g} s "
            "until it was back in view, and followed from where it was found when exactly one candidate box was found."
        )
    if cfg.check_every_s is not None:
        again += (
            f" Every {cfg.check_every_s:g} s an object in view was also looked for by name, and where two such looks in a row, "
            "with the object in view between them, found it elsewhere than the outline followed, in exactly one candidate box, "
            "it was followed from there; a look that found no candidate counted neither way."
        )
    if again:
        again += " Where several candidate boxes were found, the object was not moved."
    return (
        f"Objects named {', '.join(cfg.names)} were located by name with {finder}, taking the highest-scoring "
        f"box (at least {cfg.finder_score:g}) in the first ten seconds in which the object was found, five frames per second "
        "being searched, unless a person clicked on the object at a moment of their choosing. From there each object was "
        f"followed frame by frame as an outline with {tracker}, back to the beginning of the analysed part and on to its end, and "
        f"counted as out of view in frames where the tracker gave "
        f"it less than an even chance of being visible.{again} {checked}"
    )


def _syntax(config, spec, names) -> str:
    model = spec.params.get("syntax_model") or config.text.syntax_model
    version = spec.params.get("syntax_model_version")
    return (
        f"Each utterance was parsed on its own with spaCy {spec.backend_version} [honnibal2020] and its {model} model"
        f"{f' {version}' if version else ''}. For each speaker, the mean dependency distance [liu2008], the share of "
        "dependencies between adjacent words, subordinate clauses per utterance, lexical density and the share of each "
        "part of speech were computed."
    )


def _face_shares(config, spec, names) -> str:
    text = (
        "For each person, the share of the frames of the analysed part in which a face was found and given to them was "
        "computed from the camera their face was read from."
    )
    above = spec.params.get("au_above") or {}
    if above:
        listed = _listed([f"action unit {int(unit[2:])} above {threshold:g}" for unit, threshold in sorted(above.items())])
        text += f" Among the frames with their face, the shares with {listed} on the face model's scale were taken."
    return text


def _listening(config, spec, names) -> str:
    listed = _listed([name.replace("_", " ") for name in spec.params.get("listening", [])])
    text = (
        f"Each person's {listed} was averaged over the frames in which another person was talking and nobody else was, "
        + (
            "by the voices in the speaker diarization of the shared microphone, the listener's own laughter or murmurs "
            "included," if spec.params.get("talk_timed_by") == "voices" else "by the start and end of each utterance in the transcript,"
        )
        + " as their movement while listening."
    )
    divided = spec.params.get("per_body_size") or []
    if divided:
        text += (
            f" The average{'s' if len(divided) > 1 else ''} of {_listed([name.replace('_', ' ') for name in divided])} "
            f"{'were' if len(divided) > 1 else 'was'} divided by the person's shoulder width, "
            f"the {BODY_SIZE_QUANTILE * 100:g}th percentile of the distance between their shoulders over the recording on the "
            "camera their body was measured from, so that values filmed from different distances or at different resolutions can "
            "be compared; this holds where each person stayed at about the same distance from the camera and faced it for part "
            "of the recording."
        )
    return text


def _plugin(config, spec, names) -> str:
    backend = f", backend {spec.backend} {spec.backend_version}" if spec.backend else ""
    return f"Features from the {spec.extractor} {spec.extractor_version} extractor{backend} were included."


_WRITERS = {
    "prep.media": _prep,
    "prep.video": _video,
    "prosody.frame": _frame,
    "prosody.voice_report": _voice_report,
    "prosody.turn_pairs": _turn_pairs,
    "prosody.standard_sets": _standard_sets,
    "text.diarize": _diarize,
    "text.asr": _asr,
    "text.features": _text_features,
    "text.syntax": _syntax,
    "turns.structure": _turns,
    "turns.transitions": _transitions,
    "turns.entropy": _entropy,
    "coding.layer_a": _layer_a,
    "coding.judge": _judge,
    "pose.detect": _detect,
    "pose.keypoints": _keypoints,
    "pose.kinematics": _kinematics,
    "pose.listening": _listening,
    "face.shares": _face_shares,
    "pose.moving": _moving,
    "pose.gestures": _gestures,
    "pose.kinematics3d": _kinematics_3d,
    "pose.moving3d": _moving_3d,
    "pose.gestures3d": _gestures_3d,
    "motion.mea": _mea,
    "face.au": _face,
    "face.au_check": _au_check,
    "face.movement": _movement,
    "face.speaking": _speaking,
    "gaze.target": _gaze,
    "eyes.read": _eyes,
    "objects.touch": _touch,
    "objects.position": _position,
}
