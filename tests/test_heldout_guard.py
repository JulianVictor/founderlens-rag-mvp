"""Contract tests for the held-out safeguards (gate policy v1).

Everything readable here is synthetic. The real held-out file is only ever named in a
hand-raised audit event, which opens nothing even if the guard were broken.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from founderlens.config import load_settings
from founderlens.evaluation import validate as ev
from tests import conftest, heldout_guard
from tests.heldout_guard import GUARD, HELD_OUT_FILE, HeldOutAccessError, HeldOutGuard
from tests.test_evaluation_dataset import Writer, write_dataset

__all__ = ["write_dataset"]  # re-exported fixture

ROOT = Path(__file__).resolve().parents[1]
REASON = ["--held-out-reason", "synthetic authorization"]


# --- pytest guard ---------------------------------------------------------------------


@pytest.mark.parametrize("event", sorted(heldout_guard.GUARDED_EVENTS))
@pytest.mark.parametrize("convert", [str, lambda p: str(p).encode(), Path])
def test_guard_is_active_for_the_real_file(event: str, convert: Callable[[Path], object]) -> None:
    before = len(GUARD.violations)
    with pytest.raises(HeldOutAccessError):
        sys.audit(event, convert(HELD_OUT_FILE), "r", 0)  # raises the event; opens nothing
    assert GUARD.violations[before:] == [event]
    del GUARD.violations[before:]  # expected here, so the session must not fail


def test_guard_names_the_file_the_dataset_uses() -> None:
    expected = load_settings().evaluation_dir / ev.SPLIT_FILES[ev.HELD_OUT_SPLIT]
    assert expected == HELD_OUT_FILE
    assert not issubclass(HeldOutAccessError, Exception)  # broad handlers cannot hide it


_READERS = """
import os, pathlib, shutil, sys
from tests.heldout_guard import HeldOutAccessError, HeldOutGuard
root = pathlib.Path(sys.argv[1])
secret, other = root / "secret.jsonl", root / "other.jsonl"
os.link(secret, root / "alias.jsonl")
guard = HeldOutGuard(secret)
sys.addaudithook(guard)
os.chdir(root)
readers = {
    "open": lambda: open(secret),
    "relative": lambda: open("secret.jsonl"),
    "dotted": lambda: open(root / "x" / ".." / "secret.jsonl"),
    "read_bytes": secret.read_bytes,
    "os.open": lambda: os.open(secret, os.O_RDONLY),
    "hard link": (root / "alias.jsonl").read_text,
    "copyfile": lambda: shutil.copyfile(secret, root / "c1"),
    "copy2": lambda: shutil.copy2(secret, root / "c2"),
    "copytree": lambda: shutil.copytree(root, root.parent / "tree"),
}
for name, read in readers.items():
    try:
        read()
    except HeldOutAccessError:
        continue
    sys.exit(f"not blocked: {name}")
assert len(guard.violations) == len(readers)
assert secret.exists() and secret.stat().st_size and other.read_text() == "public"
print("all blocked")
"""


def test_guard_blocks_every_way_of_reading_a_synthetic_file(tmp_path: Path) -> None:
    root = tmp_path / "data"
    (root / "x").mkdir(parents=True)
    (root / "secret.jsonl").write_text("synthetic secret", encoding="utf-8")
    (root / "other.jsonl").write_text("public", encoding="utf-8")
    done = subprocess.run(
        [sys.executable, "-c", _READERS, str(root)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert (done.returncode, done.stdout.strip()) == (0, "all blocked"), done.stderr


def test_guard_works_when_the_file_is_not_checked_out(tmp_path: Path) -> None:
    missing = tmp_path / "missing.jsonl"
    guard = HeldOutGuard(missing)
    with pytest.raises(HeldOutAccessError):
        guard("open", (str(missing), "r", 0))
    guard("open", (str(tmp_path / "unrelated.jsonl"), "r", 0))
    guard("open", (3, "r", 0))  # an open file descriptor
    assert guard.violations == ["open"]


def test_session_fails_even_if_a_test_swallowed_the_block(monkeypatch: pytest.MonkeyPatch) -> None:
    session = SimpleNamespace(exitstatus=pytest.ExitCode.OK)
    monkeypatch.setattr(GUARD, "violations", [])
    conftest.pytest_sessionfinish(cast(pytest.Session, session))
    assert session.exitstatus == pytest.ExitCode.OK
    monkeypatch.setattr(GUARD, "violations", ["open"])
    conftest.pytest_sessionfinish(cast(pytest.Session, session))
    assert session.exitstatus == pytest.ExitCode.TESTS_FAILED


# --- validator ------------------------------------------------------------------------


@pytest.fixture
def local_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """A non-CI environment without authorization (these tests also run in CI)."""
    for name in ("CI", "GITHUB_ACTIONS", ev.HELD_OUT_ENV_VAR):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def _log(root: Path) -> Path:
    return root / "reports" / ev.HELD_OUT_ACCESS_LOG


@pytest.mark.parametrize("state", ["absent", "unreadable"])
def test_default_validation_does_not_open_the_held_out_file(
    write_dataset: Writer,
    local_env: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    state: str,
) -> None:
    local_env.setenv(ev.HELD_OUT_ENV_VAR, "1")  # the variable alone must not open it
    root = write_dataset()
    held_out = root / "evaluation" / "questions.test.jsonl"
    held_out.unlink()
    if state == "unreadable":
        held_out.mkdir()  # any attempt to read it would be an error
    assert ev.main(["--project-root", str(root)]) == 0
    out = capsys.readouterr().out
    assert "dev: 24 questions" in out
    assert "test: not opened" in out
    assert "Development split structurally valid" in out
    assert not _log(root).exists()


def test_default_validation_still_requires_a_recorded_held_out_hash(write_dataset: Writer) -> None:
    root = write_dataset()
    path = root / "evaluation" / "dataset.json"
    meta: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    del meta["files"]["questions.test.jsonl"]
    path.write_text(json.dumps(meta), encoding="utf-8")
    report = ev.validate_dataset(root / "evaluation", root / "data" / "manifest.json")
    assert report.problems == ["dataset.json: no sha256 for questions.test.jsonl"]


@pytest.mark.parametrize(
    ("env", "reason", "message"),
    [
        ({}, "approved", "also needs FOUNDERLENS_HELD_OUT_AUTHORIZED=1"),
        ({ev.HELD_OUT_ENV_VAR: "yes"}, "approved", "also needs"),
        ({ev.HELD_OUT_ENV_VAR: "1"}, "  ", "needs a written reason"),
        ({ev.HELD_OUT_ENV_VAR: "1", "CI": "true"}, "approved", "never opened in CI"),
        ({ev.HELD_OUT_ENV_VAR: "1", "GITHUB_ACTIONS": "true"}, "approved", "never opened in CI"),
    ],
)
def test_unauthorized_held_out_validation_is_refused(
    write_dataset: Writer,
    local_env: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    env: dict[str, str],
    reason: str,
    message: str,
) -> None:
    def never(*args: object, **kwargs: object) -> None:
        raise AssertionError("validation started without authorization")

    local_env.setattr(ev, "validate_dataset", never)
    for name, value in env.items():
        local_env.setenv(name, value)
    root = write_dataset()
    assert ev.main(["--project-root", str(root), "--held-out-reason", reason]) == 1
    assert message in capsys.readouterr().err
    assert not _log(root).exists()


def test_access_is_refused_when_it_cannot_be_logged(
    write_dataset: Writer,
    local_env: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    local_env.setenv(ev.HELD_OUT_ENV_VAR, "1")
    root = write_dataset()
    _log(root).mkdir(parents=True)  # a directory cannot be appended to
    assert ev.main(["--project-root", str(root), *REASON]) == 1
    captured = capsys.readouterr()
    assert "cannot record the held-out access" in captured.err
    assert "questions" not in captured.out


def test_authorized_validation_still_works_and_is_logged(
    write_dataset: Writer,
    local_env: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    local_env.setenv(ev.HELD_OUT_ENV_VAR, "1")
    root = write_dataset()
    assert ev.main(["--project-root", str(root), *REASON]) == 0
    captured = capsys.readouterr()
    assert "test: 16 questions" in captured.out
    assert "Dataset structurally valid" in captured.out
    assert "Synthetic question" not in captured.out + captured.err
    (entry,) = map(json.loads, _log(root).read_text(encoding="utf-8").splitlines())
    assert entry["reason"] == "synthetic authorization"
    assert set(entry) == {"accessed_at", "command", "reason"}


# --- CI configuration -----------------------------------------------------------------


def test_ci_never_checks_out_or_authorizes_the_held_out_file() -> None:
    workflows = sorted((ROOT / ".github" / "workflows").glob("*.y*ml"))
    assert [w.name for w in workflows] == ["ci.yml"]  # a new workflow needs its own review
    text = workflows[0].read_text(encoding="utf-8")
    assert text.count("actions/checkout@") == 1
    checkout = text.split("actions/checkout@", 1)[1].split("- name:", 1)[0]
    assert "sparse-checkout-cone-mode: false" in checkout
    patterns = checkout.split("sparse-checkout: |", 1)[1].split("#", 1)[0].split()
    assert patterns == ["/*", "!/evaluation/questions.test.jsonl"]
    assert "test ! -e evaluation/questions.test.jsonl" in text
    assert "git rev-parse HEAD:evaluation/questions.test.jsonl" in text
    assert ev.HELD_OUT_ENV_VAR not in text
    assert "--held-out-reason" not in text
