from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from src.writer import (
    load_prediction_metadata,
    read_alignments_txt,
    save_pipeline_results,
    write_json,
    zip_run_results,
)

AlignmentDict: type = dict[str, list[int]]
AlignmentTuple: type = tuple[tuple[int, ...], tuple[int, ...]]

DATASET_GOLD_DIRS: dict[str, Path] = {
    "bleualign": Path("eval-data/bleualign/gold"),
    "parice": Path("eval-data/parice/gold"),
    "dvsktt-sino": Path("eval-data/dvsktt-sino/gold"),
    "dvsktt-vie": Path("eval-data/dvsktt-vie/gold"),
}


def _to_alignment_set(
    alignments: Sequence[AlignmentDict],
    include_nulls: bool,
) -> set[AlignmentTuple]:
    """Convert alignment dicts to a deduplicated set of (source, target) tuples."""
    result: set[AlignmentTuple] = set()
    for item in alignments:
        src = tuple(item["source"])
        tgt = tuple(item["target"])
        if not include_nulls and (not src or not tgt):
            continue
        result.add((src, tgt))
    return result


def _precision_counts(
    gold_set: set[AlignmentTuple],
    test_set: set[AlignmentTuple],
) -> tuple[int, int, int, int]:
    """Count strict and lax TP/FP of test_set against gold_set."""
    src_id_to_gold_tgt_ids: dict[int, set[int]] = defaultdict(set)
    for gold_src, gold_tgt in gold_set:
        for src_id in gold_src:
            src_id_to_gold_tgt_ids[src_id].update(gold_tgt)

    tp_strict = 0
    fp_strict = 0
    tp_lax = 0
    fp_lax = 0

    for test_src, test_tgt in test_set:
        if (test_src, test_tgt) in gold_set:
            tp_strict += 1
            tp_lax += 1
        else:
            fp_strict += 1
            matched_tgt_ids = {
                tgt_id
                for src_id in test_src
                for tgt_id in src_id_to_gold_tgt_ids[src_id]
            }
            if matched_tgt_ids.intersection(test_tgt):
                tp_lax += 1
            else:
                fp_lax += 1

    return tp_strict, fp_strict, tp_lax, fp_lax


def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator > 0 else 0.0


def _compute_f1(precision: float, recall: float) -> float:
    return _safe_div(2.0 * precision * recall, precision + recall)


def _metrics_from_counts(
    tp_strict_p: int,
    fp_strict_p: int,
    tp_lax_p: int,
    fp_lax_p: int,
    tp_strict_r: int,
    fp_strict_r: int,
    tp_lax_r: int,
    fp_lax_r: int,
    lax_recall: Literal["standard", "paper-2023"],
) -> dict[str, dict[str, float]]:
    if lax_recall not in ("standard", "paper-2023"):
        raise ValueError(f"Unsupported lax_recall mode: {lax_recall!r}.")

    strict_p = _safe_div(tp_strict_p, tp_strict_p + fp_strict_p)
    strict_r = _safe_div(tp_strict_r, tp_strict_r + fp_strict_r)
    strict_f1 = _compute_f1(strict_p, strict_r)

    lax_p = _safe_div(tp_lax_p, tp_lax_p + fp_lax_p)
    if lax_recall == "standard":
        lax_r = _safe_div(tp_lax_r, tp_lax_r + fp_lax_r)
    else:
        lax_r = _safe_div(tp_lax_p, tp_lax_p + fp_strict_r)
    lax_f1 = _compute_f1(lax_p, lax_r)

    return {
        "strict": {
            "precision": strict_p,
            "recall": strict_r,
            "f1": strict_f1,
        },
        "lax": {
            "precision": lax_p,
            "recall": lax_r,
            "f1": lax_f1,
        },
    }


def evaluate_document(
    groundtruth_path: str | Path,
    prediction_path: str | Path,
    lax_recall: Literal["standard", "paper-2023"] = "standard",
    include_nulls: bool = False,
    output_path: str | Path | None = None,
) -> dict[str, dict[str, float]]:
    """Evaluate precision, recall, and F1 under strict and lax conditions from alignment files.

    Args:
        groundtruth_path: Path to ground-truth alignment text file (`[src]:[tgt]` per line).
        prediction_path: Path to predicted alignment text file (`[src]:[tgt]` per line).
        lax_recall: "standard" (symmetric reverse matching) or "paper-2023".
        include_nulls: Whether to keep alignments with an empty source or target side.
        output_path: Optional JSON file path to write the computed metrics.
    """
    groundtruth = read_alignments_txt(groundtruth_path)
    prediction = read_alignments_txt(prediction_path)

    gold_set = _to_alignment_set(groundtruth, include_nulls=include_nulls)
    pred_set = _to_alignment_set(prediction, include_nulls=include_nulls)

    tp_strict_p, fp_strict_p, tp_lax_p, fp_lax_p = _precision_counts(gold_set, pred_set)
    tp_strict_r, fp_strict_r, tp_lax_r, fp_lax_r = _precision_counts(pred_set, gold_set)

    metrics = _metrics_from_counts(
        tp_strict_p,
        fp_strict_p,
        tp_lax_p,
        fp_lax_p,
        tp_strict_r,
        fp_strict_r,
        tp_lax_r,
        fp_lax_r,
        lax_recall=lax_recall,
    )
    if output_path is not None:
        write_json(metrics, output_path)
    return metrics


def evaluate_corpus(
    groundtruth_paths: Sequence[str | Path],
    prediction_paths: Sequence[str | Path],
    lax_recall: Literal["standard", "paper-2023"] = "standard",
    include_nulls: bool = False,
    output_path: str | Path | None = None,
) -> dict[str, dict[str, float]]:
    """Evaluate micro-averaged precision, recall, and F1 across multiple alignment files.

    Args:
        groundtruth_paths: Sequence of paths to ground-truth alignment files.
        prediction_paths: Sequence of paths to predicted alignment files.
        lax_recall: "standard" (symmetric reverse matching) or "paper-2023".
        include_nulls: Whether to keep alignments with an empty source or target side.
        output_path: Optional JSON file path to write the computed corpus metrics.
    """
    if len(groundtruth_paths) != len(prediction_paths):
        raise ValueError(
            f"Document count mismatch: {len(groundtruth_paths)} != {len(prediction_paths)}."
        )

    totals = [0] * 8
    for groundtruth_path, prediction_path in zip(groundtruth_paths, prediction_paths):
        groundtruth = read_alignments_txt(groundtruth_path)
        prediction = read_alignments_txt(prediction_path)

        gold_set = _to_alignment_set(groundtruth, include_nulls=include_nulls)
        pred_set = _to_alignment_set(prediction, include_nulls=include_nulls)

        p_counts = _precision_counts(gold_set, pred_set)
        r_counts = _precision_counts(pred_set, gold_set)
        for i, val in enumerate((*p_counts, *r_counts)):
            totals[i] += val

    metrics = _metrics_from_counts(*totals, lax_recall=lax_recall)
    if output_path is not None:
        write_json(metrics, output_path)
    return metrics


def run_evaluation(
    document_name: str | None = None,
    pred_dir: str | Path | None = None,
    gold_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    lax_recall: Literal["standard", "paper-2023"] = "paper-2023",
    include_nulls: bool = False,
    create_zip: bool = True,
) -> Path:
    """Evaluate predicted alignment files against gold alignment files and save results.json."""
    resolved_output_dir = (
        Path(output_dir)
        if output_dir is not None
        else (Path("results") / document_name if document_name else Path("results"))
    )
    resolved_pred_dir = (
        Path(pred_dir) if pred_dir is not None else resolved_output_dir / "predictions"
    )
    if gold_dir is not None:
        resolved_gold_dir = Path(gold_dir)
    elif document_name and document_name in DATASET_GOLD_DIRS:
        resolved_gold_dir = DATASET_GOLD_DIRS[document_name]
    else:
        raise ValueError(
            "Provide --gold-dir or a known --document-name to locate gold alignments."
        )

    if not resolved_pred_dir.is_dir():
        raise FileNotFoundError(f"Predictions directory not found: {resolved_pred_dir}")
    if not resolved_gold_dir.is_dir():
        raise FileNotFoundError(f"Gold directory not found: {resolved_gold_dir}")

    pred_files = sorted(resolved_pred_dir.glob("*.txt"))
    if not pred_files:
        raise FileNotFoundError(f"No prediction .txt files found in: {resolved_pred_dir}")

    gold_files: list[Path] = []
    for pred_file in pred_files:
        gold_file = resolved_gold_dir / pred_file.name
        if not gold_file.is_file():
            raise FileNotFoundError(
                f"Missing gold alignment file for {pred_file.name}: {gold_file}"
            )
        gold_files.append(gold_file)

    metadata = load_prediction_metadata(resolved_output_dir / "predictions.json")
    metadata_by_type: dict[str, dict[str, Any]] = {
        str(doc["document_type"]): doc
        for doc in metadata.get("documents", [])
        if "document_type" in doc
    }

    config: dict[str, Any] = dict(metadata.get("config", {}))
    config["LAX_RECALL"] = lax_recall
    config["INCLUDE_NULLS"] = include_nulls

    document_results: list[dict[str, Any]] = []
    for gold_file, pred_file in zip(gold_files, pred_files):
        doc_type = pred_file.stem
        metrics = evaluate_document(
            gold_file,
            pred_file,
            lax_recall=lax_recall,
            include_nulls=include_nulls,
        )

        doc_meta = metadata_by_type.get(doc_type, {})
        doc_entry: dict[str, Any] = {"document_type": doc_type}
        for key in ("num_source_sentences", "num_target_sentences"):
            if key in doc_meta:
                doc_entry[key] = doc_meta[key]

        doc_entry["num_groundtruth_alignments"] = len(read_alignments_txt(gold_file))
        doc_entry["num_predicted_alignments"] = len(read_alignments_txt(pred_file))
        doc_entry["strict"] = metrics["strict"]
        doc_entry["lax"] = metrics["lax"]
        document_results.append(doc_entry)

        print(
            f"{doc_type} | "
            f"Strict F1: {metrics['strict']['f1']:.4f} "
            f"(P={metrics['strict']['precision']:.4f}, R={metrics['strict']['recall']:.4f}) | "
            f"Lax F1: {metrics['lax']['f1']:.4f} "
            f"(P={metrics['lax']['precision']:.4f}, R={metrics['lax']['recall']:.4f})"
        )

    corpus_metrics = evaluate_corpus(
        gold_files,
        pred_files,
        lax_recall=lax_recall,
        include_nulls=include_nulls,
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

    resolved_name = document_name or metadata.get("document_name") or resolved_output_dir.name
    results_path = save_pipeline_results(
        document_name=str(resolved_name),
        config=config,
        corpus_metrics=corpus_metrics,
        document_results=document_results,
        output_dir=resolved_output_dir,
    )
    print(f"\nSaved pipeline results to: {results_path.resolve()}")

    if create_zip:
        zip_paths = zip_run_results(
            results_path.parent,
            zip_path=results_path.parent.parent / f"{resolved_name}.zip",
        )
        for zip_path in zip_paths:
            print(f"Created archive: {zip_path}")

    return results_path
