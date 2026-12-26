"""Selection rules for the approved Sprint 3 tuning protocol."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Candidate:
    method: str
    lr: float
    epoch: int
    checkpoint_path: str
    target_rate: float
    reject_rate: float
    other_share: float
    macro_f1: float
    threshold: float
    score: float
    retention_drop: float
    passed_guard: bool
    agreement: float | None = None
    median_max_confidence_r: float | None = None


def _tie_key(candidate: Candidate) -> tuple[float, int, float]:
    """Deterministic tie order: fewer epochs, then lower LR."""
    return (candidate.epoch, candidate.lr)


def _better(candidate: Candidate, best: Candidate | None) -> bool:
    if best is None:
        return True
    if candidate.score < best.score - 1e-12:
        return True
    if abs(candidate.score - best.score) <= 1e-12:
        return _tie_key(candidate) < _tie_key(best)
    return False


def select_finetuning(candidates: Iterable[Candidate]) -> Candidate:
    """Select Fine-tuning's own LR/epoch pair with the retention guard.

    If no candidate passes, the smallest retention drop is selected and marked
    failed by having ``passed_guard=False``.
    """
    pool = [candidate for candidate in candidates if candidate.method == "fine_tuning"]
    if not pool:
        raise ValueError("no Fine-tuning candidates")
    passing = [candidate for candidate in pool if candidate.passed_guard]
    if passing:
        best = passing[0]
        for candidate in passing[1:]:
            if _better(candidate, best):
                best = candidate
        return best
    best = min(pool, key=lambda candidate: (candidate.retention_drop, _tie_key(candidate)))
    return replace(best, passed_guard=False)


def select_shared_pair(
    rl_candidates: Iterable[Candidate],
    salun_candidates: Iterable[Candidate],
) -> dict[str, object]:
    """Select the single LR/epoch pair shared by RL and SalUn.

    A pair is eligible only when both methods pass the retention guard.  Among
    eligible pairs, minimize the mean score; ties use fewer epochs, then lower
    LR.  If no pair passes, minimize the worse of the two retention drops and
    mark any method exceeding the guard as failed.
    """
    rl = list(rl_candidates)
    salun = list(salun_candidates)
    rl_by_pair = {(candidate.lr, candidate.epoch): candidate for candidate in rl}
    salun_by_pair = {(candidate.lr, candidate.epoch): candidate for candidate in salun}
    pairs = sorted(set(rl_by_pair).intersection(salun_by_pair))

    if not pairs:
        raise ValueError("no shared RL/SalUn LR/epoch pairs")

    eligible = []
    for pair in pairs:
        rl_candidate = rl_by_pair[pair]
        salun_candidate = salun_by_pair[pair]
        if rl_candidate.passed_guard and salun_candidate.passed_guard:
            eligible.append((pair, rl_candidate, salun_candidate))

    if eligible:
        def key(item: tuple[tuple[float, int], Candidate, Candidate]) -> tuple[float, int, float]:
            _, rl_candidate, salun_candidate = item
            mean_score = (rl_candidate.score + salun_candidate.score) / 2.0
            return (mean_score, rl_candidate.epoch, rl_candidate.lr)

        _, rl_candidate, salun_candidate = min(eligible, key=key)
        return {
            "pair": (rl_candidate.lr, rl_candidate.epoch),
            "rl": rl_candidate,
            "salun": salun_candidate,
            "eligible": True,
            "failed_methods": [],
        }

    def fallback_key(
        item: tuple[tuple[float, int], Candidate, Candidate]
    ) -> tuple[float, int, float]:
        _, rl_candidate, salun_candidate = item
        worse_drop = max(rl_candidate.retention_drop, salun_candidate.retention_drop)
        return (worse_drop, rl_candidate.epoch, rl_candidate.lr)

    _, rl_candidate, salun_candidate = min(
        ((pair, rl_by_pair[pair], salun_by_pair[pair]) for pair in pairs),
        key=fallback_key,
    )
    failed = [
        method
        for method, candidate in (
            ("RL", rl_candidate),
            ("SalUn", salun_candidate),
        )
        if not candidate.passed_guard
    ]
    return {
        "pair": (rl_candidate.lr, rl_candidate.epoch),
        "rl": rl_candidate,
        "salun": salun_candidate,
        "eligible": False,
        "failed_methods": failed,
    }