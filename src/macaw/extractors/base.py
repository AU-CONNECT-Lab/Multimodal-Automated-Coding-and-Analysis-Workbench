"""The one abstraction that matters: everything that produces features is an Extractor."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from macaw.config.schema import MacawConfig
from macaw.exceptions import GateNotClearedError
from macaw.project.manifest import FeatureSpec
from macaw.project.recording import Recording
from macaw.store.look import once
from macaw.store.schema import Scale

if TYPE_CHECKING:
    from macaw.project.segments import Segment


class Phase(str, Enum):
    PREP = "prep"                # media probing, segmentation, track extraction
    INTERACTIVE = "interactive"  # needs a human; never goes into a job array
    EXTRACT = "extract"          # the expensive per-recording work
    DERIVE = "derive"            # cheap quantities computed from extract output
    QC = "qc"
    AGGREGATE = "aggregate"      # cross-recording; one job after every recording finishes


@dataclass
class QCWarning:
    check: str
    recording_id: str
    subject_id: str | None
    severity: str                      # info | warn | fail
    message: str
    t_start: float | None = None
    t_end: float | None = None
    details: dict = field(default_factory=dict)


@dataclass
class ExtractorResult:
    rows: pd.DataFrame                              # LONG_TABLE_SCHEMA
    specs: list[FeatureSpec] = field(default_factory=list)
    keypoints: pd.DataFrame | None = None           # KEYPOINT_SCHEMA, pose backends only
    body_model: pd.DataFrame | None = None          # BODY_MODEL_SCHEMA, 3D backends only
    annotations: pd.DataFrame | None = None         # ANNOTATION_SCHEMA, coding only
    segment_rows: pd.DataFrame | None = None        # SEGMENT_TABLE_SCHEMA, the segment summary only
    artifacts: dict[str, Path] = field(default_factory=dict)
    warnings: list[QCWarning] = field(default_factory=list)


class Extractor(ABC):
    name: str
    version: str
    scale: Scale
    group: str
    phase: Phase = Phase.EXTRACT
    config_sections: tuple[str, ...] = ()
    requires: tuple[str, ...] = ()                  # other extractor names -> DAG edges
    runs_after: tuple[str, ...] = ()                # ordered after these when they run too, never pulled in by it
    resource_profile: str = "standard"              # tier name defined in hpc.yaml
    cached: bool = True                             # whether the result cache keeps a copy to replay
    packages: tuple[str, ...] = ()                  # installed distributions whose versions decide the output

    def __init__(self, config: MacawConfig):
        self.config = config

    @classmethod
    def dependencies(cls, config: MacawConfig) -> tuple[str, ...]:
        """requires, plus any step this project's settings put in front of this one."""
        return cls.requires

    @classmethod
    def ordered_after(cls, config: MacawConfig) -> tuple[str, ...]:
        """runs_after, plus any step this project's settings add."""
        return cls.runs_after

    @classmethod
    def brings_along(cls, config: MacawConfig) -> tuple[str, ...]:
        """Steps added to a run that has this one, wherever everything they need is in the run already."""
        return ()

    @classmethod
    def wanted_by_default(cls, config: MacawConfig) -> bool:
        """Whether a run that names no steps includes this one."""
        return True

    @classmethod
    def resources(cls, config: MacawConfig) -> str:
        """The hpc.yaml tier a cluster job running this step asks for."""
        return cls.resource_profile

    def prefetch(self) -> None:
        """Download whatever model this step would otherwise fetch while it runs."""
        return None

    @classmethod
    def fetches(cls, config: MacawConfig) -> bool:
        """Whether this step fetches model weights under these settings."""
        return cls.prefetch is not Extractor.prefetch

    @abstractmethod
    def check_available(self) -> None:
        """Raise BackendNotAvailableError with install instructions if deps are missing."""

    @abstractmethod
    def inputs_for(self, recording: Recording) -> list[Path]:
        """Files whose hashes go into the cache key."""

    @abstractmethod
    def run(self, recording: Recording, workspace: Path) -> ExtractorResult:
        ...

    def summarise(self, recording: Recording, start_s: float, end_s: float) -> pd.DataFrame | None:
        """This step's recording-level rows over start_s to end_s from what its run saved, cut at both edges; None without."""
        return None

    def segment_warnings(self, recording: Recording, segment: Segment) -> list[QCWarning]:
        """The warnings this step gives the whole recording, given again over one segment as summarise cuts it."""
        return []

    def extra_key(self, recording: Recording) -> str:
        """What decides this step's output for one recording besides the files it reads and its settings."""
        return ""

    def backend_info(self) -> tuple[str | None, str | None]:
        """(backend name, backend version) recorded in the manifest for reproducibility."""
        return (None, None)

    def backends(self) -> list[Backend]:
        """The backends this step runs, made without loading their libraries: each one's name, version, code and files join the cache key."""
        return []


PERSON, SOFTWARE = "person", "software"


class Pending(str):
    """What a gate waits for, reading as the whole message; plain says it without the commands, for the workbench, whose
    buttons stand for them."""

    plain: str

    def __new__(cls, text: str, plain: str):
        made = super().__new__(cls, text)
        made.plain = plain
        return made

    def __getnewargs__(self):
        return str(self), self.plain


class Gate(Extractor):
    """A step a person clears by a recorded decision. The runner checks it in-process and never schedules it."""

    phase = Phase.INTERACTIVE

    @abstractmethod
    def pending(self, recording: Recording) -> str | None:
        """None once cleared; otherwise what the person has to do."""

    def notes(self, recording: Recording) -> list[QCWarning]:
        """Warnings a cleared gate leaves behind, e.g. that a person was skipped."""
        return []

    def clear_by_itself(self, recording: Recording) -> None:
        """Record the software's own decision where the configuration lets it stand. Called by a run before pending."""
        return None

    def decided_by(self, recording: Recording) -> str | None:
        """Once cleared: PERSON where a person decided any of it, SOFTWARE where it all stood as the software had it,
        None where this recording had nothing to decide."""
        return None

    def check_available(self) -> None:
        return None

    def run(self, recording: Recording, workspace: Path) -> ExtractorResult:
        reason = self.pending(recording)
        if reason is not None:
            raise GateNotClearedError(f"{recording.recording_id}: {reason}")
        return ExtractorResult(rows=pd.DataFrame(), warnings=self.notes(recording))


class Backend(ABC):
    """A swappable implementation behind one Extractor."""

    name: str
    version: str

    @abstractmethod
    def check_available(self) -> None: ...

    def key_version(self) -> str:
        """The version the cache key holds, told without asking a server."""
        return str(self.version)

    def inputs_for(self, recording: Recording) -> list[Path]:
        """Files this backend reads besides its step's own inputs, so changing one reruns the step."""
        return []


def distribution_version(name: str) -> str:
    """An installed distribution's version, read without importing it."""
    from importlib.metadata import PackageNotFoundError, version

    def read() -> str:
        try:
            return version(name)
        except PackageNotFoundError:
            return "not installed"

    return once(("distribution", name), read)
