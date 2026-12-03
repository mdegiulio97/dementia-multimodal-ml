"""One-time access to the locked test sets (analysis plan, section 9).

A locked set may be evaluated only after the analysis plan tag exists, and only once:
every opening is appended to a local log outside the repository.
"""

import subprocess
from datetime import UTC, datetime
from pathlib import Path

from dementia_ml import paths, provenance

PLAN_TAG = "eeg-leakage-plan-v2"


def default_log() -> Path:
    return paths.data_root() / "eeg" / "lockbox.log"


def check(names: list[str], repo: Path = paths.REPO_ROOT, log: Path | None = None) -> None:
    """Raise unless the tag exists and none of ``names`` was opened. Writes nothing."""
    tags = subprocess.run(
        ["git", "tag", "-l", PLAN_TAG], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.split()
    log = Path(log or default_log())
    opened = [line.split("\t")[0] for line in log.read_text().splitlines()] if log.exists() else []
    for name in names:
        if PLAN_TAG not in tags:
            raise RuntimeError(f"locked set {name!r}: tag {PLAN_TAG} is missing")
        if name in opened:
            raise RuntimeError(f"locked set {name!r} already opened (see {log})")


def open(name: str, repo: Path = paths.REPO_ROOT, log: Path | None = None) -> None:  # noqa: A001
    check([name], repo, log)
    log = Path(log or default_log())
    log.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).isoformat(timespec="seconds")
    with log.open("a") as fh:
        fh.write(f"{name}\t{stamp}\t{provenance.git_commit()}\n")
