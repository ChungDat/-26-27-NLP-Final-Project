from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from src.scoring import labse_score


class ScoringHeuristic(ABC):
    """Base class for sentence-alignment similarity scoring heuristics."""

    name: str = "base"

    @abstractmethod
    def score(self, source_lines: Sequence[str], target_lines: Sequence[str]) -> float:
        """Return a similarity score for the given source and target lines."""


class LaBSEScorer(ScoringHeuristic):
    """Cosine similarity heuristic backed by `sentence-transformers/LaBSE`."""

    name: str = "LaBSE"

    def score(self, source_lines: Sequence[str], target_lines: Sequence[str]) -> float:
        """Compute raw LaBSE cosine similarity, returning 0.0 for null sides."""
        if not source_lines or not target_lines:
            return 0.0
        return float(labse_score(list(source_lines), list(target_lines)))


HEURISTIC_REGISTRY: dict[str, type[ScoringHeuristic]] = {
    LaBSEScorer.name: LaBSEScorer,
}


def list_heuristics() -> list[str]:
    """Return all registered heuristic names."""
    return list(HEURISTIC_REGISTRY.keys())


def get_heuristic(name: str) -> ScoringHeuristic:
    """Instantiate a registered scoring heuristic by name."""
    if name not in HEURISTIC_REGISTRY:
        available = ", ".join(HEURISTIC_REGISTRY)
        raise ValueError(f"Unknown heuristic '{name}'. Available: {available}")
    return HEURISTIC_REGISTRY[name]()
