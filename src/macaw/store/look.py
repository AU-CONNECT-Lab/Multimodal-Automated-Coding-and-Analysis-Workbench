"""One look at a project, such as the workbench drawing its grid: what is installed and each file's hash are read once within it."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Callable, Iterator, TypeVar

T = TypeVar("T")

_HELD: ContextVar[dict | None] = ContextVar("macaw_look", default=None)


@contextmanager
def look(memo: dict) -> Iterator[None]:
    token = _HELD.set(memo)
    try:
        yield
    finally:
        _HELD.reset(token)


def once(key: tuple, compute: Callable[[], T]) -> T:
    """Outside a look every ask computes afresh."""
    memo = _HELD.get()
    if memo is None:
        return compute()
    if key not in memo:
        memo[key] = compute()
    return memo[key]
