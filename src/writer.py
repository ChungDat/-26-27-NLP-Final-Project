from __future__ import annotations

import json
import shutil
import zipfile
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from src.evaluate import AlignmentDict


def write_alignments_txt(
    alignments: Sequence[AlignmentDict],
    output_path: str | Path,
) -> Path:
    """Write predicted alignments to a text file in `[src]:[tgt]` format per line."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{item['source']}:{item['target']}\n" for item in alignments]
    path.write_text("".join(lines), encoding="utf-8")
    return path


def save_pipeline_results(
    *,
    document_name: str,
    config: Mapping[str, Any],
    corpus_metrics: Mapping[str, Mapping[str, float]],
    document_results: Sequence[Mapping[str, Any]],
    predictions_by_type: Mapping[str, Sequence[AlignmentDict]],
    output_dir: str | Path = "results",
    run_id: str | None = None,
) -> Path:
    """Save full pipeline metrics, config, and per-type alignment text files.

    Args:
        document_name: Name of the dataset or document collection (e.g. "is-en_alignment-test-set").
        config: Pipeline and evaluation configuration dictionary.
        corpus_metrics: Micro-averaged strict and lax metrics across all document types.
        document_results: Per-document result dicts (containing document_type, strict, lax, etc.).
        predictions_by_type: Mapping from document_type to its predicted alignments list.
        output_dir: Root directory to store results.
        run_id: Optional subfolder name; defaults to `<document_name>_<YYYYMMDD_HHMMSS>`.

    Returns:
        Path to the saved `results.json` file.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder_name = run_id or f"{document_name}_{timestamp}"
    run_dir = Path(output_dir) / folder_name
    predictions_dir = run_dir / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)

    enriched_documents: list[dict[str, Any]] = []
    for doc in document_results:
        doc_type = str(doc["document_type"])
        pred_file = predictions_dir / f"{doc_type}-alignments.txt"
        write_alignments_txt(predictions_by_type.get(doc_type, []), pred_file)

        doc_entry = dict(doc)
        doc_entry["predictions_file"] = str(pred_file.relative_to(run_dir))
        enriched_documents.append(doc_entry)

    payload = {
        "document_name": document_name,
        "timestamp": timestamp,
        "config": dict(config),
        "corpus_metrics": {
            "strict": dict(corpus_metrics["strict"]),
            "lax": dict(corpus_metrics["lax"]),
        },
        "documents": enriched_documents,
    }

    results_path = run_dir / "results.json"
    results_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return results_path


def zip_run_results(
    run_dir: str | Path,
    zip_path: str | Path = "results.zip",
    kaggle_working_dir: str | Path = "/kaggle/working",
) -> list[Path]:
    """Package a run directory (results.json + predictions/) into results.zip.

    When running inside Kaggle (where `/kaggle/working` exists), also copies the
    zip archive to `/kaggle/working/results.zip` if `zip_path` points elsewhere.
    """
    source_dir = Path(run_dir).resolve()
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Run directory not found: {source_dir}")

    target_zip = Path(zip_path).resolve()
    target_zip.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(target_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(source_dir.rglob("*")):
            if file_path.is_file():
                zf.write(file_path, arcname=file_path.relative_to(source_dir))

    written_paths = [target_zip]
    kaggle_dir = Path(kaggle_working_dir)
    if kaggle_dir.is_dir():
        kaggle_zip = (kaggle_dir / target_zip.name).resolve()
        if kaggle_zip != target_zip:
            shutil.copy2(target_zip, kaggle_zip)
            written_paths.append(kaggle_zip)

    return written_paths
