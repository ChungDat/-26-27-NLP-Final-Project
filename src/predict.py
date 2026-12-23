from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from src.aligner import create_alignments, readjust_path, sent_align_stage_1
from src.dataloader import (
    BaseDataLoader,
    ChiSinoDataLoader,
    ChiVieDataLoader,
    DeuFraDataLoader,
    EngIslDataLoader,
)
from src.writer import save_prediction_metadata, write_alignments_txt

DATASET_CONFIG: dict[str, tuple[Path, type[BaseDataLoader]]] = {
    "bleualign": (Path("eval-data/bleualign"), DeuFraDataLoader),
    "parice": (Path("eval-data/parice"), EngIslDataLoader),
    "dvsktt-sino": (Path("eval-data/dvsktt-sino"), ChiSinoDataLoader),
    "dvsktt-vie": (Path("eval-data/dvsktt-vie"), ChiVieDataLoader),
}


def run_prediction(
    document_name: str,
    data_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    source_mode: Literal["character", "word"] = "word",
    target_mode: Literal["character", "word"] = "word",
    max_window: int = 3,
    score_threshold: float = 0.4,
    exceeding_threshold: int = 80,
    word_penalty: float = 0.01,
    free_concatenations: int = 2,
    contiguous: bool = True,
) -> Path:
    """Run alignment prediction for a dataset and write per-document `.txt` + `predictions.json`."""
    if document_name not in DATASET_CONFIG:
        raise ValueError(f"Unsupported document_name: {document_name!r}")

    default_data_dir, loader_cls = DATASET_CONFIG[document_name]
    resolved_data_dir = Path(data_dir) if data_dir is not None else default_data_dir
    resolved_output_dir = (
        Path(output_dir) if output_dir is not None else Path("results") / document_name
    )

    config: dict[str, Any] = {
        "SOURCE_MODE": source_mode,
        "TARGET_MODE": target_mode,
        "MAX_WINDOW": max_window,
        "SCORE_THRESHOLD": score_threshold,
        "EXCEEDING_THRESHOLD": exceeding_threshold,
        "WORD_PENALTY": word_penalty,
        "FREE_CONCATENATIONS": free_concatenations,
        "CONTIGUOUS": contiguous,
    }

    dataloader = loader_cls(resolved_data_dir)
    document_types = sorted(dataloader.types)
    print(f"Loaded {len(document_types)} document types: {document_types}")

    document_metadata: list[dict[str, Any]] = []
    for document_type in document_types:
        print(f"\n=== Predicting alignments for: {document_type} ===")
        sources = dataloader.sources[document_type]
        targets = dataloader.targets[document_type]

        _, predecessors = sent_align_stage_1(
            sources,
            source_mode,
            targets,
            target_mode,
            max_window,
            score_threshold,
            exceeding_threshold,
            word_penalty,
            free_concatenations,
        )
        stage_1_alignments = create_alignments(predecessors, sources, targets)
        stage_2_alignments = readjust_path(
            stage_1_alignments,
            sources,
            targets,
            score_threshold,
            contiguous,
        )

        pred_path = write_alignments_txt(
            stage_2_alignments,
            resolved_output_dir,
            document_type,
        )
        print(
            f"Saved {len(stage_2_alignments)} alignments to: {pred_path}"
        )

        document_metadata.append(
            {
                "document_type": document_type,
                "num_source_sentences": len(sources),
                "num_target_sentences": len(targets),
                "num_predicted_alignments": len(stage_2_alignments),
                "predictions_file": str(pred_path.relative_to(resolved_output_dir)),
            }
        )

    metadata_path = save_prediction_metadata(
        document_name=document_name,
        config=config,
        document_metadata=document_metadata,
        output_dir=resolved_output_dir,
    )
    print(f"\nSaved prediction metadata to: {metadata_path.resolve()}")
    return metadata_path
