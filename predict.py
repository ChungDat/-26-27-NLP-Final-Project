from __future__ import annotations

import argparse

from src.predict import DATASET_CONFIG, run_prediction


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run SentAlign alignment prediction and write prediction files."
    )
    parser.add_argument(
        "--document-name",
        required=True,
        choices=tuple(DATASET_CONFIG.keys()),
        help="Dataset name used for selecting the dataloader and output folder.",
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
    parser.add_argument(
        "--no-contiguous",
        action="store_true",
        help="Disable contiguous constraint in stage 2.",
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
        contiguous=not args.no_contiguous,
    )


if __name__ == "__main__":
    main()
