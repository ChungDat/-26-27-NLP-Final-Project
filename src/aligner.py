from __future__ import annotations

import heapq
import logging
from itertools import combinations
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from tqdm.auto import tqdm

from src.scoring import alignment_score_batch, labse_score_batch

TIE_EPS = 1e-6

logger = logging.getLogger(__name__)


def _log_milestone(label: str, current: int, total: int, next_pct: int) -> int:
    """Log progress at every 10% milestone and return the next milestone threshold."""
    if total <= 0:
        return next_pct
    pct = (current * 100) // total
    while pct >= next_pct and next_pct <= 100:
        logger.info("%s - %d%% (%d/%d)", label, next_pct, current, total)
        next_pct += 10
    return next_pct


def create_alignments(
    predecessors: dict[tuple, tuple], sources: list[str], targets: list[str]
) -> list[dict[str, list[int]]]:
    """Create list of alignments using predecessors dictionary from the last node.

    Args:
        predecessors: Dictionary of predecessor of nodes.
    """
    alignments = []
    sources_len = len(sources)
    targets_len = len(targets)

    current_node = (sources_len, targets_len)
    while current_node != (0, 0):
        predecessor = predecessors[current_node]
        source_start = predecessor[0]
        source_end = current_node[0]
        target_start = predecessor[1]
        target_end = current_node[1]

        alignment = {
            "source": list(range(source_start, source_end)),
            "target": list(range(target_start, target_end)),
        }

        alignments.append(alignment)
        current_node = predecessor

    alignments.reverse()
    return alignments


def sent_align_stage_1(
    sources: list[str],
    source_mode: Literal["character", "word"],
    targets: list[str],
    target_mode: Literal["character", "word"],
    max_window: int,
    score_threshold: float,
    exceeding_threshold: int,
    word_penalty: float,
    free_concatenations: int = 2,
) -> tuple[NDArray, dict[tuple[int, int], tuple[int, int]]]:
    """SentAlign algorithm stage 1. Scoring and build matrix score for nodes, the matrix has size of len(sources) + 1 x len(targets) + 1. A node at (i, j) indicates the algorithm has used up to sentence i-1 from source and sentence j-1 from target, 0-indexed.

    Args:
        sources: List of all sentences from source.
        source_mode: Count mode for source.
        targets: List of all sentences from target.
        target_mode: Count mode for target.
        max_window: Maximum number of sentences can be merged on each side to calculate score.
        score_threshold: LaBSE score threshold before applying deletion and insertion alignment.
        exceeding_threshold: Exceeding threshold before applying penalty.
        word_penalty: Penalty for each exceeding word.
    """
    sources_len = len(sources)
    targets_len = len(targets)
    possible_offsets = [
        (-i, -j) for i in range(1, max_window + 1) for j in range(1, max_window + 1)
    ]
    score_matrix = np.zeros((sources_len + 1, targets_len + 1))
    predecessors: dict[tuple[int, int], tuple[int, int]] = {}

    total = (sources_len + 1) * (targets_len + 1)

    with tqdm(total=total, desc="Stage 1: Aligning sentences") as pbar:
        for row in range(sources_len + 1):
            for col in range(targets_len + 1):
                if row == 0 and col == 0:
                    pbar.update(1)
                    continue

                current_node = (row, col)
                source_batch = []
                target_batch = []
                from_batch = []

                for offset in possible_offsets:
                    from_node = (row + offset[0], col + offset[1])
                    if from_node[0] < 0 or from_node[1] < 0:
                        continue

                    source: list[str] = sources[
                        from_node[0] : row
                    ]  # `sources`` is 0-indexed while `score_matrix` node (0, 0) is the initial node represents *no sentences*, so to `row` (excluded) is actually sentence `row` (included)
                    target: list[str] = targets[from_node[1] : col]  # same for target

                    source_batch.append(source)
                    target_batch.append(target)
                    from_batch.append(from_node)

                score_batch = labse_score_batch(source_batch, target_batch)  # (B,)

                if np.any(score_batch > score_threshold):
                    score_batch = alignment_score_batch(
                        source_batch,
                        source_mode,
                        target_batch,
                        target_mode,
                        score_batch,
                        exceeding_threshold,
                        word_penalty,
                        free_concatenations,
                    )

                    rows, cols = zip(*from_batch)
                    prev_scores = score_matrix[list(rows), list(cols)]  # (B,)

                    max_index = np.argmax(prev_scores + score_batch)

                    score_matrix[current_node] = (
                        score_matrix[from_batch[max_index]] + score_batch[max_index]
                    )
                    predecessors[current_node] = from_batch[max_index]
                else:
                    adj_node_1 = (current_node[0] - 1, current_node[1])
                    adj_node_2 = (current_node[0], current_node[1] - 1)
                    if adj_node_1[0] * adj_node_1[1] >= 0:
                        score_matrix[current_node] = (
                            score_matrix[adj_node_1] + score_threshold
                        )
                        predecessors[current_node] = adj_node_1
                    if (
                        adj_node_2[0] * adj_node_2[1] >= 0
                        and score_matrix[adj_node_2] + score_threshold
                        > score_matrix[current_node]
                    ):
                        score_matrix[current_node] = (
                            score_matrix[adj_node_2] + score_threshold
                        )
                        predecessors[current_node] = adj_node_2

                pbar.update(1)

    return score_matrix, predecessors


def _generate_subsets(indices: list[int], contiguous: bool) -> list[list[int]]:
    """Generate non-empty subsets of indices (contiguous subspans or all combinations)."""
    if contiguous:
        subsets: list[list[int]] = []
        for length in range(1, len(indices) + 1):
            for start in range(len(indices) - length + 1):
                subsets.append(indices[start : start + length])
        return subsets

    return [
        list(subset)
        for length in range(1, len(indices) + 1)
        for subset in combinations(indices, length)
    ]


def _best_subset_pair(
    src_indices: list[int],
    trg_indices: list[int],
    sources: list[str],
    targets: list[str],
    contiguous: bool,
) -> tuple[list[int], list[int], float] | None:
    """Find the (source_subset, target_subset) pair with the highest LaBSE score."""
    src_subsets = _generate_subsets(src_indices, contiguous)
    trg_subsets = _generate_subsets(trg_indices, contiguous)
    if not src_subsets or not trg_subsets:
        return None

    source_batch = [
        [sources[i] for i in s_sub] for s_sub in src_subsets for _ in trg_subsets
    ]
    target_batch = [
        [targets[j] for j in t_sub] for _ in src_subsets for t_sub in trg_subsets
    ]
    scores = labse_score_batch(source_batch, target_batch)

    best_score = -float("inf")
    best_pair: tuple[list[int], list[int]] | None = None
    tie_eps = TIE_EPS if contiguous else 0.0

    idx = 0
    for s_sub in src_subsets:
        for t_sub in trg_subsets:
            score = float(scores[idx])
            idx += 1
            if score > best_score + tie_eps:
                best_score = score
                best_pair = (s_sub, t_sub)

    if best_pair is None:
        return None
    return best_pair[0], best_pair[1], best_score


def _split_mn(
    src_indices: list[int],
    trg_indices: list[int],
    sources: list[str],
    targets: list[str],
    score_threshold: float,
    contiguous: bool,
) -> list[dict[str, list[int]]]:
    """Recursively split an m-n cluster by greedily picking the highest-LaBSE pair."""
    if not src_indices or not trg_indices:
        return []

    best = _best_subset_pair(src_indices, trg_indices, sources, targets, contiguous)
    if best is None:
        return []

    best_s, best_t, best_score = best
    if best_score < score_threshold:
        return []

    before_s = [i for i in src_indices if i < best_s[0]]
    before_t = [j for j in trg_indices if j < best_t[0]]
    after_s = [i for i in src_indices if i > best_s[-1]]
    after_t = [j for j in trg_indices if j > best_t[-1]]

    return (
        _split_mn(before_s, before_t, sources, targets, score_threshold, contiguous)
        + [{"source": best_s, "target": best_t}]
        + _split_mn(after_s, after_t, sources, targets, score_threshold, contiguous)
    )


def _reevaluate_alignments(
    alignments: list[dict[str, list[int]]],
    sources: list[str],
    targets: list[str],
    score_threshold: float,
    contiguous: bool,
) -> list[dict[str, list[int]]]:
    """Split m-n alignments and trim 1-n / n-1 alignments using highest LaBSE score."""
    kept: list[dict[str, list[int]]] = []
    total = len(alignments)
    next_pct = 10

    for idx, aln in enumerate(
        tqdm(alignments, desc="Stage 2: Reevaluating alignments"), start=1
    ):
        src_idx = sorted(aln["source"])
        trg_idx = sorted(aln["target"])
        if not src_idx or not trg_idx:
            next_pct = _log_milestone(
                "Stage 2: Reevaluating alignments", idx, total, next_pct
            )
            continue

        if len(src_idx) == 1 and len(trg_idx) == 1:
            kept.append({"source": src_idx, "target": trg_idx})
        elif len(src_idx) > 1 and len(trg_idx) > 1:
            kept.extend(
                _split_mn(
                    src_idx, trg_idx, sources, targets, score_threshold, contiguous
                )
            )
        else:
            best = _best_subset_pair(src_idx, trg_idx, sources, targets, contiguous)
            if best is not None:
                kept.append({"source": best[0], "target": best[1]})

        next_pct = _log_milestone(
            "Stage 2: Reevaluating alignments", idx, total, next_pct
        )

    return kept


def _neighbor_candidates(
    aln: dict[str, list[int]],
    free_sources: set[int],
    free_targets: set[int],
) -> list[tuple[str, int, list[int], list[int]]]:
    """Return valid (side, absorbed_idx, new_src, new_trg) expansion candidates."""
    src = aln["source"]
    trg = aln["target"]
    candidates: list[tuple[str, int, list[int], list[int]]] = []

    if src[0] - 1 in free_sources:
        candidates.append(("s", src[0] - 1, [src[0] - 1] + src, trg))
    if src[-1] + 1 in free_sources:
        candidates.append(("s", src[-1] + 1, src + [src[-1] + 1], trg))
    if trg[0] - 1 in free_targets:
        candidates.append(("t", trg[0] - 1, src, [trg[0] - 1] + trg))
    if trg[-1] + 1 in free_targets:
        candidates.append(("t", trg[-1] + 1, src, trg + [trg[-1] + 1]))

    return candidates


def _absorb_nulls_heap(
    kept: list[dict[str, list[int]]],
    free_sources: set[int],
    free_targets: set[int],
    sources: list[str],
    targets: list[str],
) -> None:
    """SentAlign 2.0: greedily absorb adjacent null sentences by largest LaBSE gain."""
    if not kept:
        return

    base_scores = labse_score_batch(
        [[sources[i] for i in a["source"]] for a in kept],
        [[targets[j] for j in a["target"]] for a in kept],
    ).tolist()
    versions = [0] * len(kept)
    heap: list[tuple[float, int, int, str, int, float, list[int], list[int]]] = []

    def push_candidates(aln_idx: int) -> None:
        cands = _neighbor_candidates(kept[aln_idx], free_sources, free_targets)
        if not cands:
            return
        cand_scores = labse_score_batch(
            [[sources[i] for i in c[2]] for c in cands],
            [[targets[j] for j in c[3]] for c in cands],
        )
        base = base_scores[aln_idx]
        ver = versions[aln_idx]
        for (side, absorbed_idx, new_src, new_trg), new_score in zip(
            cands, cand_scores
        ):
            delta = float(new_score) - base
            if delta > 0:
                heapq.heappush(
                    heap,
                    (
                        -delta,
                        aln_idx,
                        ver,
                        side,
                        absorbed_idx,
                        float(new_score),
                        new_src,
                        new_trg,
                    ),
                )

    for idx in range(len(kept)):
        push_candidates(idx)

    total_free = len(free_sources) + len(free_targets)
    absorbed = 0
    next_pct = 10

    with tqdm(
        total=total_free,
        desc="Stage 2: Absorbing nulls",
    ) as pbar:
        while heap:
            _, aln_idx, ver, side, absorbed_idx, new_score, new_src, new_trg = (
                heapq.heappop(heap)
            )
            if ver != versions[aln_idx]:
                continue
            free_set = free_sources if side == "s" else free_targets
            if absorbed_idx not in free_set:
                continue

            free_set.remove(absorbed_idx)
            kept[aln_idx] = {"source": new_src, "target": new_trg}
            base_scores[aln_idx] = new_score
            versions[aln_idx] += 1
            absorbed += 1
            pbar.update(1)
            next_pct = _log_milestone(
                "Stage 2: Absorbing nulls", absorbed, total_free, next_pct
            )
            push_candidates(aln_idx)


def _absorb_nulls_sequential(
    kept: list[dict[str, list[int]]],
    free_sources: set[int],
    free_targets: set[int],
    sources: list[str],
    targets: list[str],
) -> None:
    """SentAlign 1.0: sequentially absorb adjacent null sentences while score improves."""
    total_free = len(free_sources) + len(free_targets)
    absorbed = 0
    next_pct = 10

    with tqdm(
        total=total_free,
        desc="Stage 2: Absorbing nulls",
    ) as pbar:
        changed = True
        while changed:
            changed = False
            for idx, aln in enumerate(kept):
                cands = _neighbor_candidates(aln, free_sources, free_targets)
                if not cands:
                    continue
                batch_src = [[sources[i] for i in aln["source"]]] + [
                    [sources[i] for i in c[2]] for c in cands
                ]
                batch_trg = [[targets[j] for j in aln["target"]]] + [
                    [targets[j] for j in c[3]] for c in cands
                ]
                scores = labse_score_batch(batch_src, batch_trg)
                best_score = float(scores[0])
                best_cand = None
                for cand, cand_score in zip(cands, scores[1:]):
                    if float(cand_score) > best_score:
                        best_score = float(cand_score)
                        best_cand = cand
                if best_cand is not None:
                    side, absorbed_idx, new_src, new_trg = best_cand
                    (free_sources if side == "s" else free_targets).remove(absorbed_idx)
                    kept[idx] = {"source": new_src, "target": new_trg}
                    absorbed += 1
                    pbar.update(1)
                    next_pct = _log_milestone(
                        "Stage 2: Absorbing nulls", absorbed, total_free, next_pct
                    )
                    changed = True


def _fill_null_alignments(
    kept: list[dict[str, list[int]]],
    free_sources: set[int],
    free_targets: set[int],
) -> list[dict[str, list[int]]]:
    """Insert explicit null alignments for all remaining unaligned sentences."""
    result: list[dict[str, list[int]]] = []
    sorted_free_s = sorted(free_sources)
    sorted_free_t = sorted(free_targets)
    s_ptr = 0
    t_ptr = 0

    for aln in kept:
        src = aln["source"]
        trg = aln["target"]
        while s_ptr < len(sorted_free_s) and sorted_free_s[s_ptr] < src[0]:
            result.append({"source": [sorted_free_s[s_ptr]], "target": []})
            s_ptr += 1
        while t_ptr < len(sorted_free_t) and sorted_free_t[t_ptr] < trg[0]:
            result.append({"source": [], "target": [sorted_free_t[t_ptr]]})
            t_ptr += 1
        result.append(aln)

    while s_ptr < len(sorted_free_s):
        result.append({"source": [sorted_free_s[s_ptr]], "target": []})
        s_ptr += 1
    while t_ptr < len(sorted_free_t):
        result.append({"source": [], "target": [sorted_free_t[t_ptr]]})
        t_ptr += 1

    return result


def readjust_path(
    alignments: list[dict[str, list[int]]],
    sources: list[str],
    targets: list[str],
    score_threshold: float,
    contiguous: bool = True,
) -> list[dict[str, list[int]]]:
    """SentAlign Stage 2: reevaluate m-n / 1-n / n-1 clusters, absorb nulls, and fill null alignments.

    Args:
        alignments: Alignments produced by Stage 1 (`create_alignments`).
        sources: List of all sentences from source.
        targets: List of all sentences from target.
        score_threshold: Minimum LaBSE cosine similarity for m-n subset splitting.
        contiguous: If True, use SentAlign 2.0 (contiguous subspans + TIE=1e-6 + heapq absorb);
            if False, use SentAlign 1.0 (combinations + sequential absorb).
    """
    ordered = sorted(
        (a for a in alignments if a["source"] and a["target"]),
        key=lambda a: (min(a["source"]), min(a["target"])),
    )

    kept = _reevaluate_alignments(
        ordered, sources, targets, score_threshold, contiguous
    )

    used_sources = {i for a in kept for i in a["source"]}
    used_targets = {j for a in kept for j in a["target"]}
    free_sources = set(range(len(sources))) - used_sources
    free_targets = set(range(len(targets))) - used_targets

    if contiguous:
        _absorb_nulls_heap(kept, free_sources, free_targets, sources, targets)
    else:
        _absorb_nulls_sequential(kept, free_sources, free_targets, sources, targets)

    return _fill_null_alignments(kept, free_sources, free_targets)
