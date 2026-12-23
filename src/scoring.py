from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import NDArray
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("sentence-transformers/LaBSE")


def count_text(text: list[str], mode: Literal["character", "word"]) -> np.int64:
    """Count the number of characters or words in text.

    Args:
        text: List of sentences.
        mode: Count mode.
    """
    if mode == "character":
        return np.int64(len("".join(text).replace(" ", "")))
    elif mode == "word":
        return np.int64(len(" ".join(text).split()))

    raise ValueError(f"Unsupported mode: {mode}.")


def count_text_batch(
    text_batch: list[list[str]], mode: Literal["character", "word"]
) -> NDArray[np.int64]:
    """Count the number of characters or words for each item in a batch.

    Args:
        text_batch: Batch of list of sentences.
        mode: Count mode.
    """
    if mode not in ("character", "word"):
        raise ValueError(f"Unsupported mode: {mode}.")

    return np.array([count_text(text, mode) for text in text_batch], dtype=np.int64)


def labse_score(source_text: list[str], target_text: list[str]) -> np.float32:
    """Raw LaBSE cosine similarity score.

    Args:
        source_text: List of sentences from source.
        target_text: List of sentences from target.
    """
    source = " ".join(source_text)
    target = " ".join(target_text)
    embeddings = model.encode(
        [source, target], convert_to_numpy=True, normalize_embeddings=True
    )

    similarity = np.dot(embeddings[0], embeddings[1])
    return np.float32(similarity)


def labse_score_batch(
    source_batch: list[list[str]], target_batch: list[list[str]]
) -> NDArray[np.float32]:
    """Raw LaBSE cosine similarity score on batch.

    Args:
        source_batch: Batch of list of sentences from source.
        target_batch: Batch of list of sentences from target.
    """
    if len(source_batch) != len(target_batch):
        raise ValueError(
            f"Batch size mismatch: {len(source_batch)} != {len(target_batch)}."
        )
    if not source_batch:
        return np.empty(0, dtype=np.float32)

    source = [" ".join(source_text) for source_text in source_batch]
    target = [" ".join(target_text) for target_text in target_batch]

    source_embeddings = model.encode(
        source, convert_to_numpy=True, normalize_embeddings=True
    )
    target_embeddings = model.encode(
        target,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    similarity = np.sum(source_embeddings * target_embeddings, axis=1)
    return np.asarray(similarity, dtype=np.float32)


def alignment_score(
    source_text: list[str],
    source_mode: Literal["character", "word"],
    target_text: list[str],
    target_mode: Literal["character", "word"],
    score: float | np.floating,
    exceeding_threshold: int,
    word_penalty: float,
    free_concatenations: int = 2,
) -> np.float32:
    """Alignment LaBSE score with penalty-adjustments.

    Args:
        source_text: List of sentences from source.
        source_mode: Count mode for source.
        target_text: List of sentences from target.
        target_mode: Count mode for target.
        score: Raw LaBSE cosine similarity score.
        exceeding_threshold: Exceeding threshold before applying penalty.
        word_penalty: Penalty for each exceeding word.
        free_concatenations: Number of sentences in a link before merge power penalty applies.
    """
    n_exceeding_word = max(
        count_text(source_text, source_mode) - exceeding_threshold,
        np.int64(0),
    ) + max(
        count_text(target_text, target_mode) - exceeding_threshold,
        np.int64(0),
    )
    n_sentences = len(source_text) + len(target_text)
    exponent = max(1, n_sentences - free_concatenations + 1)
    scaled_score = max(float(score), 0.0) ** exponent

    return np.float32(n_sentences * scaled_score - n_exceeding_word * word_penalty)


def alignment_score_batch(
    source_batch: list[list[str]],
    source_mode: Literal["character", "word"],
    target_batch: list[list[str]],
    target_mode: Literal["character", "word"],
    score: NDArray[np.floating],
    exceeding_threshold: int,
    word_penalty: float,
    free_concatenations: int = 2,
) -> NDArray[np.float32]:
    """Alignment LaBSE score with penalty-adjustments on batch.

    Args:
        source_batch: Batch of list of sentences from source.
        source_mode: Count mode for source.
        target_batch: Batch of list of sentences from target.
        target_mode: Count mode for target.
        score: Raw LaBSE cosine similarity scores of shape (B,).
        exceeding_threshold: Exceeding threshold before applying penalty.
        word_penalty: Penalty for each exceeding word.
        free_concatenations: Number of sentences in a link before merge power penalty applies.
    """
    batch_size = len(source_batch)
    if len(target_batch) != batch_size:
        raise ValueError(f"Batch size mismatch: {batch_size} != {len(target_batch)}.")

    score_arr = np.asarray(score, dtype=np.float32)
    if score_arr.ndim != 1 or score_arr.shape[0] != batch_size:
        raise ValueError(
            f"Expected 1D score array of length {batch_size}, got shape {score_arr.shape}."
        )

    if batch_size == 0:
        return np.empty(0, dtype=np.float32)

    source_counts = count_text_batch(source_batch, source_mode)
    target_counts = count_text_batch(target_batch, target_mode)

    n_exceeding_word = np.maximum(source_counts - exceeding_threshold, 0) + np.maximum(
        target_counts - exceeding_threshold, 0
    )
    n_sentences = np.array(
        [len(s) + len(t) for s, t in zip(source_batch, target_batch)],
        dtype=np.int64,
    )
    exponents = np.maximum(1, n_sentences - free_concatenations + 1)
    scaled_scores = np.power(np.maximum(score_arr, 0.0), exponents)

    return (n_sentences * scaled_scores - n_exceeding_word * word_penalty).astype(
        np.float32
    )


if __name__ == "__main__":
    source = ["諱祿續神農氏之後也 ."]
    target = ["Nhâm Tuất nguyên niên."]

    raw = labse_score(source, target)
    alignment = alignment_score(source, "character", target, "word", raw, 4, 0.01)
    print(f"Raw score: {raw} ({type(raw)})")
    print(f"Alignment score: {alignment} ({type(alignment)})")

    raw_batch = labse_score_batch([source], [target])
    alignment_batch = alignment_score_batch(
        [source], "character", [target], "word", raw_batch, 4, 0.01
    )
    print(f"Raw batch score: {raw_batch} ({raw_batch.dtype}, {raw_batch.shape})")
    print(
        f"Alignment batch score: {alignment_batch} ({alignment_batch.dtype}, {alignment_batch.shape})"
    )
