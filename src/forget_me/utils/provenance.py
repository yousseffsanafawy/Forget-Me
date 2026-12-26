"""Git provenance captured before training.

Historical run metadata is never rewritten: this module only reads the current
repository state and returns it for the new run's meta.json.
"""

from __future__ import annotations

import subprocess


def _git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True, stderr=subprocess.DEVNULL).strip()


def git_provenance() -> dict[str, str | bool]:
    """Return HEAD, branch, porcelain status, tracked diff summary and clean flag.

    Must be called from the repository root (before training). On any git error the
    values fall back to "unknown"/empty and clean=False, so a strict run refuses.
    """
    try:
        head = _git("rev-parse", "HEAD")
    except Exception:
        head = "unknown"
    try:
        branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    except Exception:
        branch = "unknown"
    try:
        status = subprocess.check_output(["git", "status", "--porcelain"], text=True)
    except Exception:
        status = "git status unavailable"
    try:
        unstaged = subprocess.check_output(["git", "diff", "--stat"], text=True)
        staged = subprocess.check_output(["git", "diff", "--cached", "--stat"], text=True)
        tracked_diff = unstaged + staged
    except Exception:
        tracked_diff = ""
    clean = status.strip() == "" and head != "unknown"
    return {
        "head": head,
        "branch": branch,
        "status_porcelain": status,
        "tracked_diff": tracked_diff,
        "clean": clean,
    }


def require_clean(prov: dict[str, str | bool]) -> None:
    """Refuse to train unless the working tree is clean."""
    if not prov["clean"]:
        detail = str(prov["status_porcelain"]).strip() or "(no porcelain output; HEAD unknown)"
        raise RuntimeError(f"refusing to train: working tree is dirty\n{detail}")
