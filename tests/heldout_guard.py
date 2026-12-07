"""Fail-closed guard: no test process may read the real held-out question file.

``tests/conftest.py`` installs the guard before any test module is imported. It is a
Python audit hook, so it cannot be removed, has no opt-out and needs no cooperation
from the code under test. Opens and copies raise :class:`HeldOutAccessError` before any
byte is read. Each blocked attempt is also recorded, and the session fails even if the
code under test swallowed the exception.

Limits: audit hooks see only this Python process. Child processes and C libraries that
open files themselves are not covered. In CI the file is not checked out at all.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

HELD_OUT_FILE = Path(__file__).resolve().parents[1] / "evaluation" / "questions.test.jsonl"

# Reads and copies. ``shutil.copy2`` and ``copytree`` on Windows raise only CopyFile2.
GUARDED_EVENTS = frozenset({"open", "shutil.copyfile", "_winapi.CopyFile2"})


class HeldOutAccessError(BaseException):
    """Not an ``Exception``, so ``except OSError`` or ``except Exception`` cannot hide it."""


def _identity(path: str) -> tuple[int, int] | None:
    try:
        st = os.stat(path)  # noqa: PTH116  (metadata only; opens nothing)
    except (OSError, ValueError):
        return None
    return (st.st_dev, st.st_ino)


def _normal(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))  # noqa: PTH100


class HeldOutGuard:
    """An audit hook protecting one file by path and by file identity (links, aliases)."""

    def __init__(self, protected: Path) -> None:
        self._path = _normal(str(protected))
        self._file = _identity(str(protected))
        self.violations: list[str] = []

    def protects(self, candidate: object) -> bool:
        if not isinstance(candidate, (str, bytes, os.PathLike)):
            return False  # an already open file descriptor
        path = os.fsdecode(candidate)
        if _normal(path) == self._path:
            return True
        return self._file is not None and _identity(path) == self._file

    def __call__(self, event: str, args: tuple[object, ...]) -> None:
        if event in GUARDED_EVENTS and args and self.protects(args[0]):
            self.violations.append(event)
            raise HeldOutAccessError(
                f"blocked {event}: tests must not read the real held-out question file"
            )


GUARD = HeldOutGuard(HELD_OUT_FILE)
_installed = False


def install() -> None:
    """Install the process-wide guard once. Audit hooks cannot be uninstalled."""
    global _installed
    if not _installed:
        sys.addaudithook(GUARD)
        _installed = True
