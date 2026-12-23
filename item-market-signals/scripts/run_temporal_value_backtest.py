"""Print an offline expanding-window backtest for the structural value model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from market_signals.analysis.temporal_value_backtest import (  # noqa: E402
    render_temporal_value_backtest,
    run_temporal_value_backtest,
)
from market_signals.models.value_regression import MIN_TRAINING_SAMPLES  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--snapshot-dir",
        type=Path,
        help="Directory with dated gpovalues and tier-reference CSV snapshots.",
    )
    parser.add_argument(
        "--min-training-samples",
        type=int,
        default=MIN_TRAINING_SAMPLES,
        help=f"Minimum eligible historical rows required to train (default: {MIN_TRAINING_SAMPLES}).",
    )
    args = parser.parse_args()
    if args.min_training_samples < 1:
        parser.error("--min-training-samples must be at least 1")

    if args.snapshot_dir is None:
        result = run_temporal_value_backtest(
            min_training_samples=args.min_training_samples
        )
    else:
        result = run_temporal_value_backtest(
            args.snapshot_dir,
            min_training_samples=args.min_training_samples,
        )
    print(render_temporal_value_backtest(result), end="")


if __name__ == "__main__":
    main()
