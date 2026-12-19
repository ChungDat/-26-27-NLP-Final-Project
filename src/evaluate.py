from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Literal, TypeAlias

AlignmentDict: TypeAlias = dict[str, list[int]]
AlignmentTuple: TypeAlias = tuple[tuple[int, ...], tuple[int, ...]]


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
    groundtruth: Sequence[AlignmentDict],
    prediction: Sequence[AlignmentDict],
    *,
    lax_recall: Literal["standard", "paper-2023"] = "standard",
    include_nulls: bool = False,
) -> dict[str, dict[str, float]]:
    """Evaluate precision, recall, and F1 under strict and lax conditions for one document.

    Args:
        groundtruth: Ground-truth alignments as dicts with "source" and "target" index lists.
        prediction: Predicted alignments in the same format.
        lax_recall: "standard" (symmetric reverse matching) or "paper-2023".
        include_nulls: Whether to keep alignments with an empty source or target side.
    """
    gold_set = _to_alignment_set(groundtruth, include_nulls=include_nulls)
    pred_set = _to_alignment_set(prediction, include_nulls=include_nulls)

    tp_s_p, fp_s_p, tp_l_p, fp_l_p = _precision_counts(gold_set, pred_set)
    tp_s_r, fp_s_r, tp_l_r, fp_l_r = _precision_counts(pred_set, gold_set)

    return _metrics_from_counts(
        tp_s_p,
        fp_s_p,
        tp_l_p,
        fp_l_p,
        tp_s_r,
        fp_s_r,
        tp_l_r,
        fp_l_r,
        lax_recall=lax_recall,
    )


def evaluate_corpus(
    groundtruths: Sequence[Sequence[AlignmentDict]],
    predictions: Sequence[Sequence[AlignmentDict]],
    *,
    lax_recall: Literal["standard", "paper-2023"] = "standard",
    include_nulls: bool = False,
) -> dict[str, dict[str, float]]:
    """Evaluate micro-averaged precision, recall, and F1 across multiple documents.

    Args:
        groundtruths: Sequence of ground-truth alignment lists, one per document.
        predictions: Sequence of predicted alignment lists, one per document.
        lax_recall: "standard" (symmetric reverse matching) or "paper-2023".
        include_nulls: Whether to keep alignments with an empty source or target side.
    """
    if len(groundtruths) != len(predictions):
        raise ValueError(
            f"Document count mismatch: {len(groundtruths)} != {len(predictions)}."
        )

    totals = [0] * 8
    for groundtruth, prediction in zip(groundtruths, predictions):
        gold_set = _to_alignment_set(groundtruth, include_nulls=include_nulls)
        pred_set = _to_alignment_set(prediction, include_nulls=include_nulls)

        p_counts = _precision_counts(gold_set, pred_set)
        r_counts = _precision_counts(pred_set, gold_set)
        for i, val in enumerate((*p_counts, *r_counts)):
            totals[i] += val

    return _metrics_from_counts(*totals, lax_recall=lax_recall)
