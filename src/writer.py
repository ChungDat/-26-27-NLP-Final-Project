from __future__ import annotations

import json
import shutil
import zipfile
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.evaluate import AlignmentDict


def _parse_alignment_line(line: str) -> AlignmentDict:
    """Parse a single `[src]:[tgt]` line into an alignment dict."""
    left, right = line.split(":", 1)
    source = [int(x.strip()) for x in left.strip("[]").split(",") if x.strip()]
    target = [int(x.strip()) for x in right.strip("[]").split(",") if x.strip()]
    return {"source": source, "target": target}


def read_alignments_txt(file_path: str | Path) -> list[AlignmentDict]:
    """Read alignments from a text file in `[src]:[tgt]` format per line."""
    path = Path(file_path)
    alignments: list[AlignmentDict] = []
    with path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            alignments.append(_parse_alignment_line(line))
    return alignments


def write_alignments_txt(
    alignments: Sequence[AlignmentDict],
    output_dir: str | Path,
    document_type: str,
) -> Path:
    """Write predicted alignments to `<output_dir>/predictions/<document_type>.txt`."""
    path = Path(output_dir) / "predictions" / f"{document_type}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{item['source']}:{item['target']}\n" for item in alignments]
    path.write_text("".join(lines), encoding="utf-8")
    return path


def write_json(payload: Mapping[str, Any], output_path: str | Path) -> Path:
    """Write a mapping as formatted UTF-8 JSON, creating parent directories."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return path


def save_prediction_metadata(
    document_name: str,
    config: Mapping[str, Any],
    document_metadata: Sequence[Mapping[str, Any]],
    output_dir: str | Path = "results",
) -> Path:
    """Save prediction config and per-document metadata to `predictions.json`."""
    out_dir = Path(output_dir)
    payload = {
        "document_name": document_name,
        "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "config": dict(config),
        "documents": [dict(doc) for doc in document_metadata],
    }
    return write_json(payload, out_dir / "predictions.json")


def load_prediction_metadata(metadata_path: str | Path) -> dict[str, Any]:
    """Load prediction metadata JSON if it exists, otherwise return an empty dict."""
    path = Path(metadata_path)
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_pipeline_results(
    document_name: str,
    config: Mapping[str, Any],
    corpus_metrics: Mapping[str, Mapping[str, float]],
    document_results: Sequence[Mapping[str, Any]],
    output_dir: str | Path = "results",
) -> Path:
    """Save full pipeline metrics and config to `<output_dir>/results.json`.

    Args:
        document_name: Name of the dataset or document collection (e.g. "parice").
        config: Pipeline and evaluation configuration dictionary.
        corpus_metrics: Micro-averaged strict and lax metrics across all document types.
        document_results: Per-document result dicts (containing document_type, strict, lax, etc.).
        output_dir: Root directory to store results.

    Returns:
        Path to the saved `results.json` file.
    """
    out_dir = Path(output_dir)
    predictions_dir = out_dir / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)

    enriched_documents: list[dict[str, Any]] = []
    for doc in document_results:
        doc_type = str(doc["document_type"])
        pred_file = predictions_dir / f"{doc_type}.txt"

        doc_entry = dict(doc)
        doc_entry.setdefault(
            "predictions_file", str(pred_file.relative_to(out_dir))
        )
        enriched_documents.append(doc_entry)

    payload = {
        "document_name": document_name,
        "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "config": dict(config),
        "corpus_metrics": {
            "strict": dict(corpus_metrics["strict"]),
            "lax": dict(corpus_metrics["lax"]),
        },
        "documents": enriched_documents,
    }

    return write_json(payload, out_dir / "results.json")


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
