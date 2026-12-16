"""The analyses MACAW provides, each named in an analysis entry's method by its key here."""

from __future__ import annotations

import hashlib
import inspect
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


@dataclass(frozen=True)
class Builtin:
    function: Callable
    # the Methods' account of what was computed, from the settings it ran with, defaults included
    methods: Callable[[dict], str]
    # where its numbers hold, in one sentence, said wherever its table is shown; empty where they hold without one
    condition: str = ""


def condition_of(method: str) -> str:
    builtin = BUILTIN.get(method)
    return builtin.condition if builtin is not None else ""


def _registry() -> dict[str, Builtin]:
    from macaw.analysis.builtin import convergence, responses, sequences, synchrony

    return {
        "synchrony": synchrony.BUILTIN,
        "responses": responses.BUILTIN,
        "convergence": convergence.BUILTIN,
        "lag_sequences": sequences.LAG_SEQUENCES,
        "state_transitions": sequences.STATE_TRANSITIONS,
    }


BUILTIN: dict[str, Builtin] = _registry()


def effective(function: Callable, settings: dict) -> dict:
    """The settings a function ran with: the entry's, and its own defaults for the rest."""
    defaults = {
        p.name: p.default for p in list(inspect.signature(function).parameters.values())[1:]
        if p.default is not p.empty and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
    }
    return {**defaults, **settings}


def builtin_code() -> str:
    """The built-ins' code as one fingerprint, so a change to any of them computes their tables again."""
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.read_bytes())
    return f"pymacaw built-in {digest.hexdigest()[:16]}"
