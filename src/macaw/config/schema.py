"""Config schema. extra="forbid" everywhere; a typo'd key must fail loudly."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, BeforeValidator, ConfigDict, Field, PrivateAttr, field_validator, model_validator

from macaw.config.fields import added, unhashed


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class ProjectSection(_Section):
    name: str
    raw_dir: Path
    output_dir: Path
    # where relative paths in the project's files start; null = the folder of project.yaml. Settings a run keeps carry it
    root: Path | None = added(default=None)
    # bookkeeping that can be deleted without losing a result: logs, job records, cache.
    # null means it lives under output_dir; on a cluster point it at scratch
    work_dir: Path | None = None
    scratch_dir: Path | None = None
    # how a path under raw_dir maps to BIDS entities; "{group_id}" is the flat case
    recording_pattern: str = "{group_id}"
    recording_prefix: str = ""
    recording_config_dir: Path = Path("recordings")
    # one file per setup, saying what each device folder inside a recording folder holds
    setups_dir: Path = Path("setups")
    scripts_dir: Path = Path("scripts")
    # clips and files filmed or made before recording: an object of known length, a board per camera setup
    calibration_dir: Path = Path("calibration")
    # named parts of recordings that the summaries are worked out again over; no file, no segments
    segments: Path = Path("segments.csv")
    # people's standing heights, for 3D from one camera; no file, no heights
    heights: Path = Path("heights.csv")
    # people's scores on the rating scales, for macaw ratings; no file, no people's ratings
    ratings: Path = Path("ratings.csv")
    # people's scores are multiples of this, e.g. 0.5 where a final score is the mean of two coders
    ratings_step: float = Field(1.0, gt=0)
    # other signals recorded alongside, such as fNIRS, one file per row; no file, no signals
    signals: Path = added(default=Path("signals.csv"))
    # moments and stretches people marked on the recording's clock on the Segments or Signals page; no file, no marks
    marks: Path = added(default=Path("marks.csv"))
    excluded_recordings: list[str] = Field(default_factory=list)
    n_subjects: int = 2
    roles: list[str] = Field(default_factory=lambda: ["subject_1", "subject_2"])
    # every length a person enters or reads; results keep pixels and metres and are converted where shown
    units: Literal["cm", "m", "in"] = "cm"

    @field_validator("ratings_step")
    @classmethod
    def _whole_points_on_the_step(cls, value: float) -> float:
        # a scale's whole points, its lowest among them, have to lie on the step
        if abs(1 / value - round(1 / value)) > 1e-9:
            raise ValueError(f"project.ratings_step {value:g} does not go into 1; use 1, 0.5, 0.25, 0.2 or 0.1, for instance")
        return value

    @model_validator(mode="after")
    def _one_role_per_person(self) -> "ProjectSection":
        if len(self.roles) != self.n_subjects:
            raise ValueError(f"roles has {len(self.roles)} entries but n_subjects is {self.n_subjects}; give one role per person")
        # the names a voice on a shared microphone gets when it is no participant's
        taken = sorted({"none", "other"} & set(self.roles))
        if taken:
            raise ValueError(f"{', '.join(taken)} cannot be a role: it names a voice that is not one of the people")
        if "all" in self.roles:
            raise ValueError("all cannot be a role: a rating scale names everyone together by it")
        return self


class AlignSection(_Section):
    method: Literal["gcc_phat", "manual", "none"] = "gcc_phat"
    search_window_s: float = 600.0
    min_confidence: float = 0.6
    min_agreement: float = 0.5
    drift_check: bool = True
    drift_segment_s: float = 60.0
    max_drift_ppm: float = 200.0
    review: Literal["always", "flagged", "skip"] = "flagged"


class VoiceHintSection(_Section):
    # a pattern searched in each line a voice on a shared microphone said, ignoring case
    says: str
    role: str

    @field_validator("says")
    @classmethod
    def _compiles(cls, value: str) -> str:
        try:
            re.compile(value)
        except re.error as error:
            raise ValueError(f"{value!r} is not a pattern Python can read: {error}") from None
        return value


class IdentitySection(_Section):
    voice_hints: list[VoiceHintSection] = Field(default_factory=list)
    # roles from the lowest voice to the highest
    pitch_order: list[str] = Field(default_factory=list)


DEVICE_NAME = r"^[A-Za-z0-9][A-Za-z0-9_-]*$"


class CameraDevice(_Section):
    # the people this camera is read for, per kind of measure
    body: list[str] = Field(default_factory=list)
    face: list[str] = Field(default_factory=list)
    gaze: list[str] = Field(default_factory=list)
    # whose voices the camera's own sound carries; empty leaves its sound to alignment only
    hears: list[str] = Field(default_factory=list)
    # the camera also records how far each pixel is, in a depth folder beside its video; bodies on it are placed in 3D
    depth: bool = False
    # the person on whose head the camera sits, as on eye-tracking glasses; their eye tracker's export is in an eyes folder
    worn_by: str | None = added(default=None)

    def people(self) -> list[str]:
        return sorted(set(self.body) | set(self.face) | set(self.gaze))


class MicrophoneDevice(_Section):
    hears: list[str] = Field(min_length=1)


Place = tuple[float, float]


class PlacedPerson(_Section):
    # across and along the room seen from above, in project units; eye height above the floor
    at: Place | None = None
    eyes: float | None = Field(default=None, gt=0)
    # degrees clockwise from straight along the room, seen from above
    facing: float | None = None


class MeasuredCamera(_Section):
    at: Place | None = added(default=None)
    height: float | None = added(default=None, ge=0)
    facing: float | None = added(default=None)
    tilt: float | None = added(default=None, ge=-90, le=90)


class PlacedCamera(_Section):
    at: Place | None = None
    height: float | None = Field(default=None, ge=0)
    facing: float | None = None
    # degrees below level, drawn level while blank, and the picture's width as an angle
    tilt: float | None = Field(default=None, ge=-90, le=90)
    lens: float | None = Field(default=None, gt=0, lt=180)
    # the calibration its place and angles were taken from, until they are changed by hand
    calibration: str | None = None
    # the numbers a person gave before a calibration placed it, which the next placing checks against again
    measured: MeasuredCamera | None = added(default=None)


class PlacedMicrophone(_Section):
    at: Place | None = None
    height: float | None = Field(default=None, ge=0)


class PlacedThing(_Section):
    at: Place | None = None
    # its top, which is where a look at it is aimed; width and depth for drawing it
    height: float | None = Field(default=None, ge=0)
    size: Place | None = None


class RoomSection(_Section):
    """Where people, devices and things are, in project units; anything may be left out."""

    # the walls, across and along from the zero corner
    size: Place | None = None
    people: dict[str, PlacedPerson] = Field(default_factory=dict)
    cameras: dict[str, PlacedCamera] = Field(default_factory=dict)
    microphones: dict[str, PlacedMicrophone] = Field(default_factory=dict)
    things: dict[str, PlacedThing] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _thing_names(self) -> "RoomSection":
        bad = sorted(name for name in self.things if not re.fullmatch(DEVICE_NAME, name) or name in ("camera", "elsewhere", "off_screen", "unsure"))
        if bad:
            raise ValueError(f"{', '.join(bad)}: a thing's name takes letters, digits, - and _, and is not camera, elsewhere, off_screen or unsure")
        return self


class SetupSection(_Section):
    """What each device folder in a recording holds, and where things are in the room; read from setups/<name>.yaml."""

    name: str = Field(default="main", pattern=DEVICE_NAME)
    cameras: dict[str, CameraDevice] = Field(default_factory=dict)
    microphones: dict[str, MicrophoneDevice] = Field(default_factory=dict)
    room: RoomSection = Field(default_factory=RoomSection)
    # per camera, parts of its picture where nobody is read, such as a mirror: left, top, right, bottom as shares of its
    # width and height. Apart from the cameras, whose section many steps read, so that marking one runs only the naming again
    ignore: dict[str, list[tuple[float, float, float, float]]] = added(default_factory=dict)

    @model_validator(mode="after")
    def _areas(self) -> "SetupSection":
        unknown = sorted(set(self.ignore) - set(self.cameras))
        if unknown:
            raise ValueError(f"setup.ignore names {', '.join(unknown)}, which is no camera of this setup")
        for camera, areas in self.ignore.items():
            for left, top, right, bottom in areas:
                if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
                    raise ValueError(
                        f"an area to ignore on {camera} is left, top, right, bottom as shares of the picture from 0 to 1, "
                        f"not {[left, top, right, bottom]}"
                    )
        return self

    @model_validator(mode="after")
    def _devices(self) -> "SetupSection":
        names = list(self.cameras) + list(self.microphones)
        bad = sorted(name for name in names if not re.fullmatch(DEVICE_NAME, name))
        if bad:
            raise ValueError(f"{', '.join(bad)}: a device's name is its folder's name, letters, digits, - and _ only")
        both = sorted(set(self.cameras) & set(self.microphones))
        if both:
            raise ValueError(f"{', '.join(both)} is both a camera and a microphone; give each device its own name")
        unused = sorted(name for name, camera in self.cameras.items() if not camera.people() and not camera.hears and not camera.worn_by)
        if unused:
            raise ValueError(f"camera {', '.join(unused)} is read for nobody: say whom it films or hears, or remove it")
        alone: dict[str, list[str]] = {}
        for name, device in self.devices().items():
            if len(set(device.hears)) == 1:
                alone.setdefault(device.hears[0], []).append(name)
        twice = {person: names for person, names in alone.items() if len(names) > 1}
        if twice:
            person, names = sorted(twice.items())[0]
            raise ValueError(f"{' and '.join(sorted(names))} both carry {person}'s voice alone; say it of one of them")
        shared = sorted(name for name, device in self.devices().items() if len(set(device.hears)) > 1)
        if len(shared) > 1:
            raise ValueError(f"{', '.join(shared)} all carry several people's voices; voices are separated on one, so say it of one of them")
        # a person's face and gaze are read from one picture; several cameras on a body serve three dimensions
        for use in ("face", "gaze"):
            claimed: dict[str, list[str]] = {}
            for name, camera in self.cameras.items():
                for person in set(getattr(camera, use)):
                    claimed.setdefault(person, []).append(name)
            twice = {person: names for person, names in claimed.items() if len(names) > 1}
            if twice:
                person, names = sorted(twice.items())[0]
                raise ValueError(f"{' and '.join(sorted(names))} are both read for {person}'s {use}; say it of one of them")
        for kind, known in (("cameras", self.cameras), ("microphones", self.microphones)):
            unknown = sorted(set(getattr(self.room, kind)) - set(known))
            if unknown:
                raise ValueError(f"the room places {', '.join(unknown)}, which is not one of the setup's {kind}")
        clash = sorted(set(self.room.things) & set(self.devices()))
        if clash:
            raise ValueError(f"{', '.join(clash)} is both a device and a thing in the room; give each its own name")
        moving = sorted(
            name for name, placed in self.room.cameras.items() if placed.at is not None and name in self.cameras and self.cameras[name].worn_by
        )
        if moving:
            raise ValueError(f"{', '.join(moving)} is worn on the head and moves with its wearer, so the room cannot place it; take it out of the room")
        wearers: dict[str, list[str]] = {}
        for name, camera in self.cameras.items():
            if camera.worn_by:
                wearers.setdefault(camera.worn_by, []).append(name)
                own = [use for use in ("face", "gaze") if camera.worn_by in getattr(camera, use)]
                if own:
                    raise ValueError(f"{name} is worn by {camera.worn_by}, whose {' and '.join(own)} it cannot see; read it for others only")
        twice = {person: names for person, names in wearers.items() if len(names) > 1}
        if twice:
            person, names = sorted(twice.items())[0]
            raise ValueError(f"{' and '.join(sorted(names))} are both worn by {person}; say it of one of them")
        return self

    def devices(self) -> dict[str, CameraDevice | MicrophoneDevice]:
        return {**self.cameras, **self.microphones}

    def worn_moving(self) -> list[str]:
        """What holds only in part for a camera worn on the head that is read for people in its picture."""
        return [
            f"{name} is worn on {camera.worn_by}'s head and read for {', '.join(camera.people())}: speeds, motion energy, "
            f"head turns and places in its picture also carry {camera.worn_by}'s own head movement"
            for name, camera in sorted(self.cameras.items()) if camera.worn_by and camera.people()
        ]

    def named_people(self) -> set[str]:
        named: set[str] = set()
        for camera in self.cameras.values():
            named |= set(camera.people()) | set(camera.hears) | ({camera.worn_by} if camera.worn_by else set())
        for microphone in self.microphones.values():
            named |= set(microphone.hears)
        return named


class VideoSection(_Section):
    normalise: bool = True
    fps: float | None = Field(default=None, gt=0)
    quality: int = Field(default=17, ge=0, le=51)
    encoder: Literal["libx264", "h264_nvenc"] = "libx264"

    @model_validator(mode="after")
    def _fps_needs_normalise(self) -> "VideoSection":
        if self.fps is not None and not self.normalise:
            raise ValueError("video.fps changes the frame rate while re-encoding, so it needs video.normalise: true")
        return self


class SegmentSection(_Section):
    task_start_s: float | None = None
    task_end_s: float | None = None
    keep_last_s: float | None = Field(default=None, gt=0)
    # marks with these names are stretches cut out of the analysis; a recording's own stretches are in its keys
    cut_marks: list[str] = unhashed(default_factory=list)

    @model_validator(mode="after")
    def _one_start(self) -> "SegmentSection":
        if self.keep_last_s is not None and self.task_start_s is not None:
            raise ValueError("segment.keep_last_s and segment.task_start_s both say where the analysis starts; set one")
        return self


class ProsodySection(_Section):
    backend: str = "parselmouth"
    fallback_chain: list[str] = Field(default_factory=lambda: ["parselmouth", "librosa", "builtin"])
    frame_step_s: float = Field(default=0.01, gt=0)
    f0_min_hz: float = Field(default=75.0, gt=0)
    f0_max_hz: float = Field(default=500.0, gt=0)
    f0_range_by_role: dict[str, tuple[float, float]] = Field(default_factory=dict)
    standard_sets: list[Literal["eGeMAPSv02", "ComParE_2016"]] = Field(
        default_factory=lambda: ["eGeMAPSv02"]
    )
    min_voiced_fraction: float = Field(default=0.1, ge=0, le=1)

    @model_validator(mode="after")
    def _pitch_ranges(self):
        ranges = {"prosody.f0_min_hz and f0_max_hz": (self.f0_min_hz, self.f0_max_hz)}
        ranges.update({f"prosody.f0_range_by_role {role}": pair for role, pair in self.f0_range_by_role.items()})
        bad = [name for name, (low, high) in ranges.items() if not 0 < low < high]
        if bad:
            raise ValueError(f"{', '.join(bad)} must give a lowest pitch above 0 and below the highest")
        return self


class TextSection(_Section):
    asr_backend: str = "qwen3"
    asr_model: str | None = None
    language: str | None = None
    device: str = "auto"
    compute_type: str = "float16"
    diarization: str = "per_track"
    diarizer: str = "nemotron"
    diarization_model: str | None = None
    extra_voices: int = Field(default=0, ge=0)
    voice_review: Literal["always", "flagged", "skip"] = "always"
    # share of each voice's speech that must agree for names to stand after the voices are separated again; 1: only the same
    voice_names_overlap: float = added(default=0.95, gt=0, le=1)
    crosstalk_margin_db: float = 6.0
    word_timestamps: bool = True
    embedding_model: str | None = None
    syntax_model: str = "en_core_web_sm"
    first_use_min_speakers: int = Field(default=2, ge=2)
    # left out wherever speakers' words are compared: who said a word first, and lexical overlap
    exclude_words: Literal["none", "english_stopwords"] | Path = "english_stopwords"
    first_use_words: Path | None = None
    # name -> a file of words or phrases; each gives the sentences holding one per minute
    word_lists: dict[str, Path] = Field(default_factory=dict)

    @field_validator("diarization")
    @classmethod
    def _microphones(cls, value: str) -> str:
        if value in ("pyannote", "nemotron"):
            raise ValueError(
                f"text.diarization says how the voices reach the microphones (per_track, shared, none); for one shared microphone "
                f"write text.diarization: shared, and text.diarizer: {value} for the model that tells the voices apart"
            )
        return value

    @field_validator("word_lists")
    @classmethod
    def _list_names(cls, value: dict[str, Path]) -> dict[str, Path]:
        bad = [name for name in value if not re.fullmatch(r"[a-z][a-z0-9_]*", name)]
        if bad:
            raise ValueError(f"{', '.join(bad)}: a word list's name becomes part of a feature name; use lower-case letters, digits and _")
        return value


class PoseSection(_Section):
    backend: str | None = None
    model: str | None = None
    device: str = "auto"
    min_confidence: float = 0.3
    # role -> its own cut, applied to each person's points once they are named
    min_confidence_by_role: dict[str, float] = added(default_factory=dict)
    input_size: int = 1280
    review: Literal["always", "flagged", "skip"] = "flagged"
    track_repair: bool = True
    track_repair_max_gap_s: float = 1.0
    # someone back in view after longer than this unseen, taken as the same person by place, waits for a person
    rejoin_review_s: float = added(10.0)
    # a naming kept as it stood holds on a rerun where each person's box is where it was in this share of frames
    names_overlap: float = unhashed(default=0.95, gt=0, le=1)
    # on a camera nobody clicked, suggest who is who: most in view for one person; head motion, own mics or qc.look for several
    suggest_names: bool = False

    @field_validator("min_confidence_by_role")
    @classmethod
    def _cuts(cls, value: dict[str, float]) -> dict[str, float]:
        bad = sorted(role for role, cut in value.items() if not 0.0 <= cut <= 1.0)
        if bad:
            raise ValueError(f"pose.min_confidence_by_role gives {', '.join(bad)} a value outside 0 to 1")
        return value


class MeasureSection(_Section):
    name: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    person: str
    joints: list[str] = Field(default_factory=list)
    # "self" measures within the person
    to_person: str
    to_joints: list[str] = Field(default_factory=list)
    # a built-in name, or file.function from project.scripts_dir
    method: str = "distance"
    per_body_size: bool = False
    # with 3D, a script method runs on the points in the room too; built-in methods always do
    in_3d: bool = False
    # time spent under a value: in the measure's own unit, and for 3D in project.units (shoulder widths with per_body_size)
    below: float | None = None
    below_3d: float | None = None


class GestureSection(_Section):
    tier: str | None = None
    annotator: str | None = None
    # in the keypoints' length unit per second, so each project sets them for its own videos
    still_speed: float | None = Field(default=None, gt=0)
    peak_prominence: float | None = Field(default=None, gt=0)
    # project.units per second, for pose.gestures3d; without them gestures are measured from the picture only
    still_speed_3d: float | None = Field(default=None, gt=0)
    peak_prominence_3d: float | None = Field(default=None, gt=0)
    holds: Literal["each_hand", "both_hands"] = "each_hand"

    @model_validator(mode="after")
    def _thresholds_with_a_tier(self) -> "GestureSection":
        if self.tier and (self.still_speed is None or self.peak_prominence is None):
            raise ValueError(
                "gestures.tier is set, so still_speed and peak_prominence are needed too, in pixels per second "
                "for these videos; the wrist speeds pose.kinematics writes help to choose them"
            )
        return self


class MovingSection(_Section):
    # in the keypoints' length unit per second, so each project sets it for its own videos; unset leaves pose.moving out
    speed: float | None = added(default=None, gt=0)
    # project.units per second, for pose.moving3d
    speed_3d: float | None = added(default=None, gt=0)
    min_s: float = added(default=0.15, ge=0)
    join_s: float = added(default=0.15, ge=0)


class KinematicsSection(_Section):
    smoothing_s: float = 0.3
    measures: list[MeasureSection] = Field(default_factory=list)
    gestures: GestureSection = Field(default_factory=GestureSection)
    moving: MovingSection = added(default_factory=MovingSection)
    # movement series averaged over the frames where another person talks alone, e.g. upper_body_speed or motion_energy
    listening: list[str] = Field(default_factory=list)
    # the lengths among them (distances, speeds) divided by the person's shoulder width; motion_energy and angles stay as they are
    listening_per_body_size: bool = False

    @model_validator(mode="after")
    def _distinct_names(self) -> "KinematicsSection":
        names = [measure.name for measure in self.measures]
        repeated = sorted({name for name in names if names.count(name) > 1})
        if repeated:
            raise ValueError(f"two measures are called {', '.join(repeated)}; give each its own name")
        return self


class ScaleSection(_Section):
    # in project.units per pixel; written by hand, these win over any measurement, and a role's own wins over everyone's
    per_px: float | None = Field(default=None, gt=0)
    per_px_by_role: dict[str, float] = Field(default_factory=dict)
    # a clip in project.calibration_dir measured with macaw set-scale --calibration, for recordings not measured on their own video
    calibration: str | None = None
    # share by which a person's apparent size may change over a recording before the report flags it
    max_size_change: float = Field(default=0.1, gt=0)
    # length of the stretches compared; long ones miss people walking about, short ones flag a moment bent over
    size_window_s: float = Field(default=30.0, gt=0)

    @model_validator(mode="after")
    def _positive_by_role(self) -> "ScaleSection":
        bad = sorted(role for role, value in self.per_px_by_role.items() if value <= 0)
        if bad:
            raise ValueError(f"scale.per_px_by_role must be above 0, not for {', '.join(bad)}")
        return self


BOARD_SQUARE_MM, BOARD_MARKER_MM = 75.0, 56.0


@dataclass(frozen=True)
class BoardSize:
    squares_x: int
    squares_y: int
    square_mm: float
    marker_mm: float
    dictionary: str


class BoardSection(_Section):
    squares_x: int = Field(default=7, ge=3)
    squares_y: int = Field(default=5, ge=3)
    # in project.units, as printed and measured with a ruler; it sets the scale of everything in 3D. Blank is the
    # board as drawn; a marker left blank keeps its share of the square
    square: float | None = Field(default=None, gt=0)
    marker: float | None = Field(default=None, gt=0)
    dictionary: Literal["4X4_50", "4X4_100", "5X5_50", "5X5_100", "6X6_50", "6X6_250"] = "5X5_100"

    def in_mm(self, units: str) -> BoardSize:
        per_mm = {"cm": 10.0, "m": 1000.0, "in": 25.4}[units]
        square = self.square * per_mm if self.square is not None else BOARD_SQUARE_MM
        marker = self.marker * per_mm if self.marker is not None else square * BOARD_MARKER_MM / BOARD_SQUARE_MM
        return BoardSize(self.squares_x, self.squares_y, square, marker, self.dictionary)


class Pose3DSection(_Section):
    # a folder of board clips, one per camera, or a calibration .toml, in project.calibration_dir
    calibration: str | None = None
    # what an imported calibration's translations are in, when the file does not say
    units: Literal["mm", "cm", "m"] = "mm"
    board: BoardSection = Field(default_factory=BoardSection)
    # a camera whose view of a point lands further than this from where the others place it is left out of that point
    max_reprojection_px: float = Field(default=15.0, gt=0)
    # board clips are read at this interval
    board_every_s: float = Field(default=0.2, gt=0)
    # 3D from each person's own camera by a body model: multihmr, or a runner script in project.scripts_dir; none without
    one_camera: str | None = None
    # the body model reads every nth frame of the video
    one_camera_every: int = Field(default=1, ge=1)
    # how sure the body model must be that a person is there; lower finds more people, small children especially
    one_camera_threshold: float = Field(default=0.1, gt=0, lt=1)


class FaceSection(_Section):
    backend: str = "pyfeat"
    model: str | None = None
    device: str = "auto"
    batch_size: int = 16
    action_units: bool = True
    landmarks: bool = True
    blink_min_eye_px: float = 5.0
    # action unit -> the value above which a frame counts, on the face model's scale; no default, the project sets it
    au_above: dict[str, float] = Field(default_factory=dict)
    gaze: bool = False
    check_model: str | None = None
    check_backend: str | None = None


class GazeSection(_Section):
    backend: str = "gazelle"
    model: str | None = None
    device: str = "auto"
    batch_size: int = Field(default=16, ge=1)
    tolerance_deg: float | None = Field(default=None, gt=0, lt=180)
    min_look_s: float = Field(default=0.2, ge=0)


def thing_slug(name: str) -> str:
    """A thing's name as part of a feature name: lower case, words joined by underscores."""
    return re.sub(r"[^0-9a-z]+", "_", name.strip().lower()).strip("_") or "thing"


class ObjectsSection(_Section):
    names: list[str] = added(default_factory=list)
    finder: str = added(default="sam3")
    finder_model: str | None = added(default=None)
    finder_score: float = added(default=0.35, gt=0, lt=1)
    tracker: str = added(default="sam3")
    tracker_model: str | None = added(default=None)
    device: str = added(default="auto")
    review: Literal["always", "flagged", "skip"] = added(default="always")
    refind_after_s: float | None = added(default=1.0, gt=0)
    check_every_s: float | None = added(default=None, gt=0)
    # px of the picture, so each project sets it for its own videos; unset leaves objects.touch out
    touch_px: float | None = added(default=None, ge=0)

    @model_validator(mode="after")
    def _names(self) -> "ObjectsSection":
        if len(set(self.names)) != len(self.names):
            raise ValueError("objects.names names a thing twice")
        # their features and tiers are named by the slug, so two names alike but for case or marks would share them
        by_slug: dict[str, list[str]] = {}
        for name in self.names:
            by_slug.setdefault(thing_slug(name), []).append(name)
        alike = [" and ".join(names) for names in by_slug.values() if len(names) > 1]
        if alike:
            raise ValueError(f"objects.names: {'; '.join(alike)} differ only in case or marks and would share their measures' names")
        clash = sorted(set(self.names) & {"elsewhere", "off_screen", "unsure", "camera"})
        clash += sorted(name for name in self.names if thing_slug(name) in _TAKEN_SLUGS and name not in clash)
        if clash:
            raise ValueError(f"objects.names cannot use {', '.join(clash)}, which MACAW already uses")
        slugs = {thing_slug(name): name for name in self.names}
        # looks_at_<thing>_share of one thing would be looks_at_<thing> of a thing named "<thing> share"
        shadowed = [
            f"{slugs[stem]} and {name}" for name in self.names for ending in ("_share", "_n")
            if thing_slug(name).endswith(ending) and (stem := thing_slug(name)[: -len(ending)]) in slugs
        ]
        if shadowed:
            raise ValueError(f"objects.names: {'; '.join(shadowed)} would share their measures' names; rename one of them")
        return self


# a thing so named would take the name of a measure between people, as looks_at_share or gaze_share_on_head
_TAKEN_SLUGS = {"share", "n", "head"}


class MotionSection(_Section):
    rois: dict[str, tuple[int, int, int, int]] = Field(default_factory=dict)
    threshold: int = Field(default=10, ge=0, le=254)
    smoothing_s: float = Field(default=0.0, ge=0)


class TurnsSection(_Section):
    max_gap_s: float = 2.0
    interruption_overlap_s: float = 0.5
    smooth_transfer_gap_s: float = 0.2
    silence_min_s: float = 1.0
    window_s: float | None = Field(default=None, gt=0)
    window_hop_s: float | None = Field(default=None, gt=0)
    permutation_entropy_order: int = Field(default=3, ge=2)
    # on a shared microphone, a voice stretch this short with no word in it is taken for noise
    min_voice_s: float = added(default=0.2, ge=0)
    # talk inside another person's turn up to this long is a backchannel, longer an attempt to take the floor
    backchannel_max_s: float = added(default=1.0, gt=0)


ShownToModel = Literal["timing", "pitch", "loudness", "rate", "frames"]
# the entities of recording_pattern a note to the model can be given by
NOTE_ENTITIES = ("group_id", "session_id", "task", "run")


def _text_keys(value):
    # YAML reads a value such as 2 as a number; a recording's entity is text
    if isinstance(value, dict):
        return {entity: {str(key): text for key, text in values.items()} if isinstance(values, dict) else values for entity, values in value.items()}
    return value


def _known_entities(value: dict) -> dict:
    unknown = sorted(set(value) - set(NOTE_ENTITIES))
    if unknown:
        raise ValueError(f"notes_by is keyed by {', '.join(NOTE_ENTITIES)}, not {', '.join(unknown)}")
    return value


NotesBy = Annotated[dict[str, dict[str, str]], BeforeValidator(_text_keys), AfterValidator(_known_entities)]


class LLMSection(_Section):
    provider: str = "ollama"
    model: str | None = None
    base_url: str | None = None
    temperature: float = 0.3
    max_tokens: int = 8192
    timeout_s: int = 1800
    # requests under way at once within one task
    concurrency: int = Field(default=1, ge=1)
    n_samples: int = Field(default=5, ge=1)
    seed: int = 0
    allow_abstain: bool = True
    review_threshold: float = Field(default=0.7, ge=0, le=1)
    review_random: int = Field(default=5, ge=0)
    batch_size: int = Field(default=20, ge=1)
    context_units: int = Field(default=5, ge=0)
    coded_roles: list[str] = Field(default_factory=list)
    show: list[ShownToModel] = Field(default_factory=lambda: ["timing"])
    notes: str = ""
    # a note per value of a recording entity, told after notes: {task: {a_task: "..."}}
    notes_by: NotesBy = Field(default_factory=dict)
    examples: Path | None = None
    reasons: bool = False
    think: bool | None = None

    def is_local(self) -> bool:
        from macaw.coding.llm.backends import BACKEND_GROUP
        from macaw.extractors import get_backend

        return get_backend(BACKEND_GROUP, self.provider).is_local


class JudgeVersion(_Section):
    """What another coding by the language model changes; anything left out is as in coding.codebook and coding.llm."""

    codebook: Path | None = None
    provider: str | None = None
    model: str | None = None
    base_url: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    concurrency: int | None = Field(default=None, ge=1)
    n_samples: int | None = Field(default=None, ge=1)
    seed: int | None = None
    allow_abstain: bool | None = None
    review_threshold: float | None = Field(default=None, ge=0, le=1)
    batch_size: int | None = Field(default=None, ge=1)
    context_units: int | None = Field(default=None, ge=0)
    coded_roles: list[str] | None = None
    show: list[ShownToModel] | None = None
    notes: str | None = None
    notes_by: NotesBy | None = None
    examples: Path | None = None
    reasons: bool | None = None
    think: bool | None = None


class RatingFrames(_Section):
    """Frames of the video shown between the lines of a rating's transcript."""

    # written as from; the resolved settings keep from_, which reads back as well
    model_config = ConfigDict(extra="forbid", validate_assignment=True, validate_by_name=True, validate_by_alias=True)

    # seconds between two frames, from the start of each part rated
    every_s: float = Field(default=1.0, gt=0)
    # pixels of a frame's longer side once cropped; none sends it as the camera filmed it, for the server to scale
    long_side: int | None = Field(default=None, ge=32)
    # people: one box round the named people's bodies over the analysed window; whole: the whole picture; or
    # [x0, y0, x1, y1] in the video's pixels, as a recording's own settings can give
    crop: Literal["people", "whole"] | tuple[float, float, float, float] = "people"
    # share of the box's width and height added on each side
    margin: float = Field(default=0.1, ge=0)
    # recording, from_recording: a listed recording is shown the other's frames, as a control for what the frames show
    from_: Path | None = added(default=None, alias="from")
    # people: everything but the outlines of the people named on the camera is painted mid-grey
    keep: Literal["people"] | None = added(default=None)

    @field_validator("crop")
    @classmethod
    def _box(cls, value):
        if isinstance(value, tuple) and not (0 <= value[0] < value[2] and 0 <= value[1] < value[3]):
            raise ValueError("crop as a box is [x0, y0, x1, y1] in pixels, x0 below x1 and y0 below y1")
        return value


# a rating's transcript setting that shows the model frames of the video alone
NO_TRANSCRIPT = "none"


class RatingVersion(_Section):
    """One rating of whole recordings by the language model: its scales, and what differs from coding.llm."""

    scales: Path
    # in_use: the transcript every step reads; recognised: the recogniser's, where a person corrected it; none: frames only
    transcript: Literal["in_use", "recognised", "none"] = "in_use"
    # named segments rated one by one; empty rates the whole analysed window
    segments: list[str] = Field(default_factory=list)
    provider: str | None = None
    model: str | None = None
    base_url: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    concurrency: int | None = Field(default=None, ge=1)
    n_samples: int | None = Field(default=None, ge=1)
    seed: int | None = None
    show: list[ShownToModel] | None = None
    notes: str | None = None
    notes_by: NotesBy | None = None
    reasons: bool | None = None
    think: bool | None = None
    # the model lists the numbered lines its score rests on, each checked against the transcript
    evidence: bool = added(default=False)
    # parts of other conversations people rated, shown after each scale's definition
    examples: Path | None = added(default=None)
    # recording, scale, start_s, end_s: each scale rated from the lines in its marked stretches only
    excerpts: Path | None = added(default=None)
    # frames of the video between the lines; only for a model on this machine or the lab's server
    frames: RatingFrames | None = added(default=None)

    @field_validator("segments")
    @classmethod
    def _once_each(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("segments names a segment twice")
        return value

    @model_validator(mode="after")
    def _excerpts_or_segments(self) -> "RatingVersion":
        if self.excerpts is not None and self.segments:
            raise ValueError("a rating takes excerpts or segments, not both")
        return self

    @model_validator(mode="after")
    def _frames_without_transcript(self) -> "RatingVersion":
        if self.transcript != NO_TRANSCRIPT:
            return self
        if self.frames is None:
            raise ValueError("transcript: none shows the model only frames of the video, so the version needs frames, e.g. frames: {every_s: 5.0}")
        if self.show:
            raise ValueError(f"transcript: none shows no lines, so there is no {', '.join(self.show)} to show; leave show out of the version")
        return self


# what a rating takes from coding.llm, unless the version says otherwise
RATING_LLM_KEYS = (
    "provider", "model", "base_url", "temperature", "max_tokens", "concurrency", "n_samples", "seed", "show", "notes", "notes_by",
    "reasons", "think",
)
# a version's keys that change how its step runs and not what it gives, so they stay out of its cache key
RUN_ONLY_KEYS = ("concurrency",)


class ImportedTier(_Section):
    person: str | None = None
    tier: str | None = None
    labels: dict[str, str] = Field(default_factory=dict)


class CodingSection(_Section):
    layers: list[Literal["A", "B", "C"]] = Field(default_factory=lambda: ["A"])
    codebook: Path | None = None
    backchannel_lexicon: list[str] = Field(default_factory=list)
    backchannel_max_s: float = 1.0
    min_turn_internal_pause_s: float = 0.2
    llm: LLMSection = Field(default_factory=LLMSection)
    judges: dict[str, JudgeVersion] = Field(default_factory=dict)
    ratings: dict[str, RatingVersion] = Field(default_factory=dict)
    imports: dict[str, ImportedTier] = Field(default_factory=dict)

    @field_validator("judges", "ratings")
    @classmethod
    def _judge_names(cls, value: dict) -> dict:
        # the name becomes a step name, a file name and a coder in agreement
        bad = [name for name in value if not re.fullmatch(r"[A-Za-z0-9_]+", name)]
        if bad:
            raise ValueError(f"{', '.join(bad)}: a version's name takes letters, digits and _ only")
        return value

    @field_validator("ratings")
    @classmethod
    def _frames_own_key(cls, value: dict[str, RatingVersion]) -> dict[str, RatingVersion]:
        framed = [name for name, version in value.items() if version.show and "frames" in version.show]
        if framed:
            raise ValueError(f"{', '.join(framed)}: a rating takes frames as its own key, e.g. frames: {{every_s: 1.0}}, not in show")
        return value

    def rating_settings(self, version: str) -> tuple[RatingVersion, LLMSection]:
        """A rating's own settings and the model settings it uses, coding.llm with what the version changes."""
        own = self.ratings[version]
        changes = {key: value for key, value in own.model_dump(exclude_none=True).items() if key in RATING_LLM_KEYS}
        if own.transcript == NO_TRANSCRIPT:
            # the timing and voice coding.llm shows belong to lines, which this version has none of
            changes["show"] = []
        return own, self.llm.model_copy(update=changes)

    def judge_settings(self, version: str | None = None) -> tuple[Path | None, LLMSection]:
        """The codebook and model settings of one coding by the language model; None is coding.llm's own."""
        if version is None:
            return self.codebook, self.llm
        changes = self.judges[version].model_dump(exclude_none=True)
        codebook = changes.pop("codebook", self.codebook)
        return codebook, self.llm.model_copy(update=changes)


class LookSection(_Section):
    provider: str = "ollama"
    model: str | None = None
    base_url: str | None = None
    timeout_s: int = 300
    # role -> what that person looks like; only the people described have their names checked
    people: dict[str, str] = Field(default_factory=dict)
    random_check: int = Field(default=5, ge=0)
    # requests kept under way at once; this server may not be coding.llm's
    concurrency: int = Field(default=1, ge=1)

    def llm(self) -> LLMSection:
        """The same server settings as coding.llm takes, answering as plainly as it can."""
        return LLMSection(
            provider=self.provider, model=self.model, base_url=self.base_url, timeout_s=self.timeout_s, temperature=0.0, max_tokens=512,
            concurrency=self.concurrency,
        )


class QCSection(_Section):
    checks: list[str] = Field(
        default_factory=lambda: [
            "transcript_match",
            "mouth_match",
            "track_quality",
            "octave_error",
            "motion_energy",
            "au_agreement",
            "scale",
            "gaze_labels",
        ]
    )
    fail_fast: bool = False
    # per role or subject id; a median above it means the whole track may be an octave high
    f0_median_max_by_role: dict[str, float] = Field(default_factory=dict)
    report_downsample_px: int = 2000
    # long-table features the report's overview draws; empty draws movement, distance and kinematics.measures
    overview_features: list[str] = Field(default_factory=list)
    review_max_candidates: int = 40
    review_baseline: int = 25
    review_seed: int = 0
    note_tags: list[str] = Field(default_factory=lambda: ["trim the start", "trim the end", "rerun", "wrong file", "poor sound", "leave out"])
    look: LookSection = Field(default_factory=LookSection)


class ExecutionSection(_Section):
    n_workers: int = 4
    # None: one per graphics card the run may use
    gpu_workers: int | None = Field(default=None, ge=1)
    cache: bool = True
    cache_dir: Path | None = None
    output_rules: Path | None = None
    job_name_prefix: str = "macaw"


class SignalsSection(_Section):
    # how the head's gyroscope axes are named in a file's aux, matched without regard to case
    gyro: str = added(default="gyro")
    # s around the offset the files' start times give; None searches everywhere the files overlap
    search_window_s: float | None = added(default=None, gt=0)
    min_confidence: float = added(default=0.3, ge=0, le=1)
    min_agreement: float = added(default=0.5, ge=0, le=1)
    segment_s: float = added(default=60.0, gt=0)
    review: Literal["always", "flagged", "skip"] = added(default="always")
    # coding tiers (tier, or tier/coder when several coded it), marks and segments written as events for nirspipe
    events: list[str] = added(default_factory=list)
    # marks written as stretches nirspipe leaves out
    bad_marks: list[str] = added(default_factory=list)


class EyesSection(_Section):
    # how an eye tracker's export is read: table, or a reader a package or project script adds
    reader: str = added(default="table")


class PipelineSection(_Section):
    # extractor or group names; empty means every installed extractor
    run: list[str] = Field(default_factory=list)
    # the user's own grouping; the package imposes no division into modalities
    groups: dict[str, list[str]] = Field(default_factory=dict)


class GUISection(_Section):
    mode: Literal["window", "browser", "server"] = "window"
    host: str = "127.0.0.1"
    port: int = 8050


class AnalysisEntry(BaseModel):
    # every key besides these is a setting, handed to the analysis by name
    model_config = ConfigDict(extra="allow", validate_assignment=True)

    # names its table, analysis/<name>.csv
    name: str = unhashed(pattern=r"^[a-z][a-z0-9_]*$")
    # a built-in name, or file.function from project.scripts_dir
    method: str = unhashed()

    def settings(self) -> dict[str, Any]:
        return dict(self.model_extra or {})


class MacawConfig(_Section):
    project: ProjectSection
    setup: SetupSection = Field(default_factory=SetupSection)
    align: AlignSection = Field(default_factory=AlignSection)
    identity: IdentitySection = Field(default_factory=IdentitySection)
    segment: SegmentSection = Field(default_factory=SegmentSection)
    video: VideoSection = Field(default_factory=VideoSection)
    prosody: ProsodySection = Field(default_factory=ProsodySection)
    text: TextSection = Field(default_factory=TextSection)
    pose: PoseSection = Field(default_factory=PoseSection)
    kinematics: KinematicsSection = Field(default_factory=KinematicsSection)
    scale: ScaleSection = Field(default_factory=ScaleSection)
    pose3d: Pose3DSection = Field(default_factory=Pose3DSection)
    face: FaceSection = Field(default_factory=FaceSection)
    gaze: GazeSection = Field(default_factory=GazeSection)
    objects: ObjectsSection = added(default_factory=ObjectsSection)
    signals: SignalsSection = added(default_factory=SignalsSection)
    eyes: EyesSection = added(default_factory=EyesSection)
    # second-level analyses macaw analyze runs on the exported results, keyed by their own; no step reads them
    analysis: list[AnalysisEntry] = unhashed(default_factory=list)
    motion: MotionSection = Field(default_factory=MotionSection)
    turns: TurnsSection = Field(default_factory=TurnsSection)
    coding: CodingSection = Field(default_factory=CodingSection)
    qc: QCSection = Field(default_factory=QCSection)
    execution: ExecutionSection = Field(default_factory=ExecutionSection)
    gui: GUISection = Field(default_factory=GUISection)
    pipeline: PipelineSection = Field(default_factory=PipelineSection)
    # parameters for extractors installed from other packages, keyed by extractor name
    plugins: dict[str, dict[str, Any]] = Field(default_factory=dict)
    # the project's settings a recording's own file was laid over, from which another recording's are made
    _project: MacawConfig | None = PrivateAttr(default=None)
    primary: list[str] = Field(default_factory=list)

    @field_validator("analysis")
    @classmethod
    def _one_table_per_name(cls, value: list[AnalysisEntry]) -> list[AnalysisEntry]:
        names = [entry.name for entry in value]
        twice = sorted({name for name in names if names.count(name) > 1})
        if twice:
            raise ValueError(f"analysis has two entries named {', '.join(twice)}; each names its own table")
        return value

    @model_validator(mode="after")
    def _identity_roles(self) -> "MacawConfig":
        unknown = sorted(self.setup.named_people() - set(self.project.roles))
        if unknown:
            raise ValueError(
                f"setup {self.setup.name} names {', '.join(unknown)}, which project.roles does not have ({', '.join(self.project.roles)})"
            )
        named = [hint.role for hint in self.identity.voice_hints] + list(self.identity.pitch_order)
        unknown = sorted(set(named) - set(self.project.roles))
        if unknown:
            raise ValueError(
                f"identity names {', '.join(unknown)}, which project.roles does not have ({', '.join(self.project.roles)})"
            )
        unknown = sorted(set(self.pose.min_confidence_by_role) - set(self.project.roles))
        if unknown:
            raise ValueError(
                f"pose.min_confidence_by_role names {', '.join(unknown)}, which project.roles does not have ({', '.join(self.project.roles)})"
            )
        unknown = sorted(set(self.scale.per_px_by_role) - set(self.project.roles))
        if unknown:
            raise ValueError(
                f"scale.per_px_by_role names {', '.join(unknown)}, which project.roles does not have ({', '.join(self.project.roles)})"
            )
        unknown = sorted(set(self.setup.room.people) - set(self.project.roles))
        if unknown:
            raise ValueError(f"setup {self.setup.name} places {', '.join(unknown)} in the room, which project.roles does not have ({', '.join(self.project.roles)})")
        clash = sorted(set(self.setup.room.things) & set(self.project.roles))
        if clash:
            raise ValueError(f"{', '.join(clash)} is both a role and a thing in the room; give the thing another name")
        clash = sorted(set(self.objects.names) & set(self.project.roles))
        if clash:
            raise ValueError(f"objects.names names {', '.join(clash)}, which are roles; people are followed anyway")
        board = self.pose3d.board.in_mm(self.project.units)
        if board.marker_mm >= board.square_mm:
            raise ValueError("pose3d.board.marker must be smaller than its square")
        return self

    @model_validator(mode="after")
    def _notes_by_pattern(self) -> "MacawConfig":
        named = set(re.findall(r"\{([a-z_]+)\}", self.project.recording_pattern))
        given = {"coding.llm": self.coding.llm.notes_by}
        given.update({f"coding.judges.{name}": version.notes_by for name, version in self.coding.judges.items()})
        given.update({f"coding.ratings.{name}": version.notes_by for name, version in self.coding.ratings.items()})
        for where, notes_by in given.items():
            absent = sorted(set(notes_by or {}) - named)
            if absent:
                raise ValueError(
                    f"{where}.notes_by gives notes by {', '.join(absent)}, which project.recording_pattern "
                    f"({self.project.recording_pattern}) does not have"
                )
        return self


# Which sections a recordings/<id>.yaml file may touch. Everything else is a hard error:
# a recording must never be able to redirect output_dir or change the scheduler.
RECORDING_OVERRIDABLE: tuple[str, ...] = (
    "setup",
    "segment",
    "prosody",
    "text",
    "pose",
    "kinematics",
    "scale",
    "pose3d",
    "face",
    "gaze",
    "objects",
    "motion",
    "turns",
    "coding",
    "plugins",
)

# Which config keys hold a path whose *contents* belong in the hash. Hashing the path
# instead would let a changed codebook reuse a stale cache entry.
# Keys that take a name or a file or folder; a relative one found next to project.yaml is read from there.
NAME_OR_PATH_FIELDS: tuple[str, ...] = (
    "text.asr_model",
    "text.diarization_model",
    "text.embedding_model",
    "text.syntax_model",
    "pose.model",
    "face.model",
)

CONTENT_HASHED_PATHS: tuple[str, ...] = (
    "coding.codebook",
    "coding.judges.*.codebook",
    "coding.ratings.*.scales",
    "coding.ratings.*.examples",
    "coding.llm.examples",
    "coding.judges.*.examples",
    "execution.output_rules",
    *NAME_OR_PATH_FIELDS,
)
