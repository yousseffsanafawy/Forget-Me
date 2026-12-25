"""Sprint 2.3 - train the target-specific Retrained reference (61-way, no target images)."""

from __future__ import annotations

import argparse
from pathlib import Path

from forget_me.training.train import RunConfig, execute_run
from forget_me.utils.config import PATHS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", required=True, help="target public ID to exclude (e.g. P25)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--limit", type=int, default=0, help="smoke test: cap images per split")
    parser.add_argument("--out", default=None)
    parser.add_argument("--run-id", default=None, help="suffix so repeated runs do not overwrite")
    parser.add_argument(
        "--require-clean",
        action="store_true",
        help="refuse to train unless the working tree is clean",
    )
    parser.add_argument(
        "--deterministic-mode",
        choices=["warn_only", "strict", "off"],
        default="warn_only",
        help="deterministic algorithm mode (default: warn_only)",
    )
    args = parser.parse_args()

    cfg = RunConfig(
        method="retrain",
        target_public_id=args.target,
        seed=args.seed,
        epochs=args.epochs,
        limit=args.limit,
        out_root=Path(args.out) if args.out else PATHS.runs,
        run_id=args.run_id,
        require_clean=args.require_clean,
        deterministic_mode=args.deterministic_mode,
    )
    print(execute_run(cfg))


if __name__ == "__main__":
    main()
