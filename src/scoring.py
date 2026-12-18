from __future__ import annotations

from typing import Literal

from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim

model = SentenceTransformer("sentence-transformers/LaBSE")


def count_text(text: list[str], mode: Literal["character", "word"]) -> int:
    """Count the number of characters or words in text.

    Args:
        text: List of sentences.
        mode: Count mode.
    """

    if mode == "character":
        return len("".join(text).replace(" ", ""))
    elif mode == "word":
        return len(" ".join(text).split())

    raise ValueError(f"Unsupported mode: {mode}.")


def labse_score(source_text: list[str], target_text: list[str]) -> float:
    """Raw LaBSE cosine similarity score.

    Args:
        source_text: List of sentences from source.
        target_text: List of sentences from target.
    """
    source = " ".join(source_text)
    target = " ".join(target_text)
    embeddings = model.encode(
        [source, target], convert_to_tensor=True, normalize_embeddings=True
    )

    similarity = cos_sim(embeddings[0], embeddings[1])
    return similarity.cpu().item()


def alignment_score(
    source_text: list[str],
    source_mode: Literal["character", "word"],
    target_text: list[str],
    target_mode: Literal["character", "word"],
    score: float,
    exceeding_threshold: int,
    word_penalty: int,
) -> float:
    """Alignment LaBSE score with penalty-adjustments.

    Args:
        source_text: List of sentences from source.
        source_mode: Count mode for source.
        target_text: List of sentences from target.
        target_mode: Count mode for target.
        score: Raw LaBSE cosine similarity score.
        exceeding_threshold: Exceeding threshold before applying penalty.
        word_penalty: Penalty for each exceeding word.
    """
    n_exceeding_word = max(
        count_text(source_text, source_mode) - exceeding_threshold,
        0,
    ) + max(
        count_text(target_text, target_mode) - exceeding_threshold,
        0,
    )
    n_sentences = len(source_text) + len(target_text)

    return n_sentences * score - n_exceeding_word * word_penalty


if __name__ == "__main__":
    source = ["諱祿續神農氏之後也 ."]
    target = ["Nhâm Tuất nguyên niên."]

    raw = labse_score(source, target)
    alignment = alignment_score(source, "character", target, "word", 4, 0.01)
    print(f"Raw score: {raw}")
    print(f"Alignment score: {alignment}")
