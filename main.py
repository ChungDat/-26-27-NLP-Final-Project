from __future__ import annotations

import argparse
from pathlib import Path

from src.aligner import create_alignments, readjust_path, sent_align_stage_1
from src.dataloader import DeuFraDataLoader, EngIslDataLoader
from src.evaluate import evaluate_corpus, evaluate_document
from src.writer import save_pipeline_results, zip_run_results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the SentAlign pipeline and package outputs into results.zip."
    )
    parser.add_argument(
        "--document-name",
        required=True,
        choices=("bleualign", "parice"),
        help="Dataset name used for labeling the run output.",
    )
    parser.add_argument(
        "--data-dir",
        required=True,
        choices=("eval-data/bleualign", "eval-data/parice"),
        help="Path to dataset directory.",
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
    return parser.parse_args()


def run_pipeline(args: argparse.Namespace) -> Path:
    data_dir = Path(args.data_dir) if args.data_dir else Path(args.document_name)
    contiguous = not args.no_contiguous

    config = {
        "SOURCE_MODE": args.source_mode,
        "TARGET_MODE": args.target_mode,
        "MAX_WINDOW": args.max_window,
        "SCORE_THRESHOLD": args.score_threshold,
        "EXCEEDING_THRESHOLD": args.exceeding_threshold,
        "WORD_PENALTY": args.word_penalty,
        "CONTIGUOUS": contiguous,
        "LAX_RECALL": args.lax_recall,
        "INCLUDE_NULLS": args.include_nulls,
    }

    if data_dir == Path("eval-data/bleualign"):
        dataloader = DeuFraDataLoader(data_dir)
    elif data_dir == Path("eval-data/parice"):
        dataloader = EngIslDataLoader(data_dir)
    else:
        raise ValueError(f"Invalid data_dir: {data_dir}")
    document_types = sorted(dataloader.types)
    print(f"Loaded {len(document_types)} document types: {document_types}")

    groundtruths = []
    predictions = []
    predictions_by_type = {}
    document_results = []

    for document_type in document_types:
        print(f"\n=== Running pipeline for: {document_type} ===")
        sources = dataloader.sources[document_type]
        targets = dataloader.targets[document_type]
        groundtruth = dataloader.alignments[document_type]

        _, predecessors = sent_align_stage_1(
            sources,
            args.source_mode,
            targets,
            args.target_mode,
            args.max_window,
            args.score_threshold,
            args.exceeding_threshold,
            args.word_penalty,
        )
        stage_1_alignments = create_alignments(predecessors, sources, targets)
        stage_2_alignments = readjust_path(
            stage_1_alignments,
            sources,
            targets,
            args.score_threshold,
            contiguous,
        )

        metrics = evaluate_document(
            groundtruth,
            stage_2_alignments,
            lax_recall=args.lax_recall,
            include_nulls=args.include_nulls,
        )

        groundtruths.append(groundtruth)
        predictions.append(stage_2_alignments)
        predictions_by_type[document_type] = stage_2_alignments

        document_results.append(
            {
                "document_type": document_type,
                "num_source_sentences": len(sources),
                "num_target_sentences": len(targets),
                "num_groundtruth_alignments": len(groundtruth),
                "num_predicted_alignments": len(stage_2_alignments),
                "strict": metrics["strict"],
                "lax": metrics["lax"],
            }
        )

        print(
            f"{document_type} | "
            f"Strict F1: {metrics['strict']['f1']:.4f} "
            f"(P={metrics['strict']['precision']:.4f}, R={metrics['strict']['recall']:.4f}) | "
            f"Lax F1: {metrics['lax']['f1']:.4f} "
            f"(P={metrics['lax']['precision']:.4f}, R={metrics['lax']['recall']:.4f})"
        )

    corpus_metrics = evaluate_corpus(
        groundtruths,
        predictions,
        lax_recall=args.lax_recall,
        include_nulls=args.include_nulls,
    )

    print("\n=== Corpus Micro-Averaged Metrics ===")
    print(
        f"Strict -> P: {corpus_metrics['strict']['precision']:.4f}, "
        f"R: {corpus_metrics['strict']['recall']:.4f}, "
        f"F1: {corpus_metrics['strict']['f1']:.4f}"
    )
    print(
        f"Lax    -> P: {corpus_metrics['lax']['precision']:.4f}, "
        f"R: {corpus_metrics['lax']['recall']:.4f}, "
        f"F1: {corpus_metrics['lax']['f1']:.4f}"
    )

    results_path = save_pipeline_results(
        document_name=args.document_name,
        config=config,
        corpus_metrics=corpus_metrics,
        document_results=document_results,
        predictions_by_type=predictions_by_type,
        output_dir=Path("results") / args.document_name,
    )
    print(f"\nSaved pipeline results to: {results_path.resolve()}")

    zip_paths = zip_run_results(
        results_path.parent, zip_path=Path("results") / (args.document_name + ".zip")
    )
    for zip_path in zip_paths:
        print(f"Created archive: {zip_path}")

    return results_path


def main() -> None:
    args = parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()
