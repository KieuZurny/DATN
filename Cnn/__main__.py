"""
Command-Line Interface for CNN Modulation Recognition.

Commands:
    python -m Cnn inspect-data --data <npz_path>
    python -m Cnn train --config <config_json> --data <npz_path> [--branches A B C] [--output-dir <dir>]
    python -m Cnn evaluate --run-dir <dir> --data <npz_path> [--split test]

References:
- docs/specifications/cnn_build_prompt.md (Section 6)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from Cnn.config import TrainConfig
from Cnn.data import format_inspection_report, inspect_dataset
from Cnn.evaluate import evaluate_run_directory
from Cnn.train import train_pipeline
from ofdm.project_paths import resolve_project_path


def build_parser() -> argparse.ArgumentParser:
    """Construct CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="python -m Cnn",
        description="CNN Modulation Recognition for OFDM Baseband Signals (A/B/C branches).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True, help="Subcommand to execute")

    # 1. inspect-data
    inspect_parser = subparsers.add_parser(
        "inspect-data",
        help="Inspect dataset integrity, schema, distributions, and power stats.",
    )
    inspect_parser.add_argument(
        "--data",
        type=str,
        required=True,
        help="Path to .npz dataset file (e.g. data/smoke/cnn_smoke_216_v1/ofdm_baseline_demo.npz)",
    )

    # 2. train
    train_parser = subparsers.add_parser(
        "train",
        help="Train independent CNN models for specified branches and seeds.",
    )
    train_parser.add_argument(
        "--config",
        type=str,
        help="Training JSON configuration (smoke by default; baseline architecture for three scenarios).",
    )
    train_data = train_parser.add_mutually_exclusive_group(required=True)
    train_data.add_argument(
        "--data",
        type=str,
        help="Path to .npz dataset file (e.g. data/smoke/cnn_smoke_216_v1/ofdm_baseline_demo.npz)",
    )
    train_data.add_argument(
        "--scenario-data", nargs=3, metavar="TH=PATH",
        help="Three dataset assignments (TH1=... TH2=... TH5=...) for batch-interleaved training.",
    )
    train_parser.add_argument(
        "--branches",
        nargs="+",
        choices=["A", "B", "C"],
        help="Branch(es) to train (e.g. --branches A B C or --branches A). Overrides config.",
    )
    train_parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        help="Training seed(s) (e.g. --seeds 2026 2027 2028). Overrides config.",
    )
    train_parser.add_argument(
        "--output-dir",
        type=str,
        help="Output directory (defaults to outputs/cnn/smoke or outputs/cnn/scenarios).",
    )
    train_parser.add_argument(
        "--device",
        type=str,
        choices=["auto", "cpu", "cuda"],
        help="Compute device (auto, cpu, cuda). Overrides config.",
    )
    train_parser.add_argument(
        "--max-epochs",
        type=int,
        help="Maximum training epochs. Overrides config.",
    )
    train_parser.add_argument(
        "--batch-size",
        type=int,
        help="Mini-batch size. Overrides config.",
    )
    train_parser.add_argument(
        "--lr",
        type=float,
        help="Learning rate for Adam optimizer. Overrides config.",
    )

    # 3. evaluate
    eval_parser = subparsers.add_parser(
        "evaluate",
        help="Evaluate saved checkpoints in a run directory on a specific dataset split.",
    )
    eval_parser.add_argument(
        "--run-dir",
        type=str,
        required=True,
        help="Directory containing trained model checkpoints (e.g. outputs/cnn/smoke)",
    )
    eval_parser.add_argument(
        "--data",
        type=str,
        help="Dataset path for a single-dataset run. Omit for all test sets in a three-scenario run.",
    )
    eval_parser.add_argument(
        "--split",
        type=str,
        choices=["train", "val", "test"],
        default="test",
        help="Dataset split to evaluate on (default: test).",
    )
    eval_parser.add_argument(
        "--device",
        type=str,
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Compute device for inference (default: auto).",
    )
    eval_parser.add_argument(
        "--latency-runs",
        type=int,
        default=50,
        help="Number of timed iterations for CNN & branch latency benchmark (0 to disable, default: 50).",
    )

    return parser


def _dispatch(args: argparse.Namespace) -> int:
    """Execute a parsed command."""
    if args.command == "inspect-data":
        data_p = resolve_project_path(args.data)
        if not data_p.is_file():
            print(f"Error: Dataset file not found at '{data_p}'", file=sys.stderr)
            return 1
        summary = inspect_dataset(data_p)
        print(format_inspection_report(summary))
        return 0

    elif args.command == "train":
        config = TrainConfig() if args.scenario_data and not args.config else TrainConfig.from_json(
            resolve_project_path(args.config or "Cnn/configs/cnn_smoke.json")
        )

        # Apply CLI overrides
        if args.branches is not None:
            config.branches = list(args.branches)
        if args.seeds is not None:
            config.training_seeds = list(args.seeds)
        if args.device is not None:
            config.device = str(args.device)
        if args.max_epochs is not None:
            config.max_epochs = int(args.max_epochs)
        if args.batch_size is not None:
            config.batch_size = int(args.batch_size)
        if args.lr is not None:
            config.learning_rate = float(args.lr)

        config.validate()

        if args.scenario_data:
            from Cnn.scenario_experiment import train_scenarios
            assignments = [item.partition("=") for item in args.scenario_data]
            if any(not name or not sep or not path for name, sep, path in assignments):
                raise ValueError("Use --scenario-data TH1=path TH2=path TH5=path")
            train_scenarios(
                {name: path for name, _, path in assignments}, config, args.output_dir or "outputs/cnn/scenarios",
            )
            return 0

        data_p = resolve_project_path(args.data)
        if not data_p.is_file():
            print(f"Error: Dataset file not found at '{data_p}'", file=sys.stderr)
            return 1

        train_pipeline(
            data_path=data_p,
            config=config,
            output_dir=args.output_dir or "outputs/cnn/smoke",
        )
        return 0

    elif args.command == "evaluate":
        r_dir = resolve_project_path(args.run_dir)
        if not r_dir.is_dir():
            print(f"Error: Run directory not found at '{r_dir}'", file=sys.stderr)
            return 1

        if args.data is None and (r_dir / "scenario_manifest.json").is_file() and args.split == "test":
            from Cnn.scenario_experiment import evaluate_scenarios
            evaluate_scenarios(r_dir, device=args.device)
            return 0
        if args.data is None:
            raise ValueError("Specify --data for a single-dataset evaluation or use the recorded test scenarios.")
        data_p = resolve_project_path(args.data)
        if not data_p.is_file():
            print(f"Error: Dataset file not found at '{data_p}'", file=sys.stderr)
            return 1

        res = evaluate_run_directory(
            run_dir=r_dir,
            data_path=data_p,
            split=args.split,
            device=args.device,
            measure_latency=args.latency_runs > 0,
            latency_runs=max(0, int(args.latency_runs)),
        )
        if res.get("status") == "empty_split":
            return 2
        return 0

    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point with actionable errors for invalid inputs and run collisions."""
    args = build_parser().parse_args(argv)
    try:
        return _dispatch(args)
    except (ValueError, OSError, RuntimeError, FloatingPointError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
