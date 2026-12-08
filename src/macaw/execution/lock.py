"""One `macaw run` or `macaw analyze` per output directory at a time; the operating system drops the lock when the process ends."""

from __future__ import annotations

import errno
import os
import sys
from contextlib import contextmanager
from pathlib import Path

from macaw.exceptions import MacawError
from macaw.logging_setup import get_logger

LOCK_NAME = ".macaw_run.lock"

# the errors that mean another process holds the lock; any other means the file system cannot lock
_HELD = {errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES, errno.EDEADLK}


@contextmanager
def run_lock(output_dir: Path, command: str = "macaw run"):
    path = Path(output_dir) / LOCK_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(path, "a+")
    try:
        try:
            _acquire(handle)
        except OSError as error:
            if error.errno not in _HELD:
                get_logger("lock").warning(
                    "the file system of %s cannot lock files (%s), so nothing stops another macaw run "
                    "or macaw analyze from writing there at the same time",
                    output_dir,
                    error.strerror or error,
                )
            else:
                handle.seek(0)
                holder = handle.read().strip() or "macaw process"
                raise MacawError(
                    f"another {holder} is writing to {output_dir}; wait for it to finish or stop it"
                ) from None
        handle.seek(0)
        handle.truncate()
        handle.write(f"{command} (pid {os.getpid()})")
        handle.flush()
        yield
    finally:
        handle.close()


def _acquire(handle) -> None:
    if sys.platform == "win32":
        import msvcrt

        # a byte far past the pid text, so the holder can still rewrite the text it locks out others with
        handle.seek(1 << 20)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
