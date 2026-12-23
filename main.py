from __future__ import annotations

import argparse
from pathlib import Path

from src.evaluate import run_evaluation
from src.predict import DATASET_CONFIG, run_prediction


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the SentAlign prediction and evaluation pipeline."
    )
    parser.add_argument(
        "--document-name",
        required=True,
        choices=tuple(DATASET_CONFIG.keys()),
        help="Dataset name used for selecting the dataloader and labeling output.",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Optional override path to dataset directory.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional override path to output directory (default: results/<document-name>).",
    )
    parser.add_argument(
        "--source-mode",
        choices=("character", "word"),
        default="word",
    )
    parser.add_argument(
        "--target-mode",
        choices=("character", "word"),
        default="word",
    )
    parser.add_argument("--max-window", type=int, default=3)
    parser.add_argument("--score-threshold", type=float, default=0.4)
    parser.add_argument("--exceeding-threshold", type=int, default=80)
    parser.add_argument("--word-penalty", type=float, default=0.01)
    parser.add_argument("--free-concatenations", type=int, default=2)
    parser.add_argument(
        "--no-contiguous",
        action="store_true",
        help="Disable contiguous constraint in stage 2.",
    )
    parser.add_argument(
        "--lax-recall",
        choices=("standard", "paper-2023"),
        default="paper-2023",
    )
    parser.add_argument(
        "--include-nulls",
        action="store_true",
        help="Include null alignments during evaluation.",
    )
    parser.add_argument(
        "--no-zip",
        action="store_true",
        help="Skip packaging results into a .zip archive.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_prediction(
        document_name=args.document_name,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        source_mode=args.source_mode,
        target_mode=args.target_mode,
        max_window=args.max_window,
        score_threshold=args.score_threshold,
        exceeding_threshold=args.exceeding_threshold,
        word_penalty=args.word_penalty,
        free_concatenations=args.free_concatenations,
        contiguous=not args.no_contiguous,
    )
    gold_dir = Path(args.data_dir) / "gold" if args.data_dir else None
    run_evaluation(
        document_name=args.document_name,
        gold_dir=gold_dir,
        output_dir=args.output_dir,
        lax_recall=args.lax_recall,
        include_nulls=args.include_nulls,
        create_zip=not args.no_zip,
    )


if __name__ == "__main__":
    main()
