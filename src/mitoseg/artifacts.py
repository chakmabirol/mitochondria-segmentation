"""Atomic result records, file checksums, and run locks."""

import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any


def save_json(path: Path, value: Any) -> None:
    """Write the complete record before replacing its destination."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as staging:
        temporary = Path(staging) / path.name
        temporary.write_text(
            json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)


def read_json(path: Path) -> Any:
    """Read a local result or state record."""
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    """Identify a file by its exact bytes."""
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


@contextmanager
def run_lock(path: Path) -> Iterator[None]:
    """Reject concurrent writers and release the operating-system lock on close."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as lock:
        try:
            if os.name == "nt":
                from msvcrt import LK_NBLCK, locking

                lock.seek(0)
                locking(lock.fileno(), LK_NBLCK, 1)
            else:
                from fcntl import LOCK_EX, LOCK_NB, flock

                flock(lock, LOCK_EX | LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Could not acquire run lock {path}") from error
        yield
