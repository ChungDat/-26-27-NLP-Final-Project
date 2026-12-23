from __future__ import annotations

import argparse

from src.evaluate import DATASET_GOLD_DIRS, run_evaluation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate predicted alignment files against gold alignment files."
    )
    parser.add_argument(
        "--document-name",
        default=None,
        choices=tuple(DATASET_GOLD_DIRS.keys()),
        help="Dataset name used for inferring default pred/gold/output directories.",
    )
    parser.add_argument(
        "--pred-dir",
        default=None,
        help="Directory containing predicted alignment .txt files.",
    )
    parser.add_argument(
        "--gold-dir",
        default=None,
        help="Directory containing gold alignment .txt files.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory where results.json will be saved (default: results/<document-name>).",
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
    run_evaluation(
        document_name=args.document_name,
        pred_dir=args.pred_dir,
        gold_dir=args.gold_dir,
        output_dir=args.output_dir,
        lax_recall=args.lax_recall,
        include_nulls=args.include_nulls,
        create_zip=not args.no_zip,
    )


if __name__ == "__main__":
    main()
