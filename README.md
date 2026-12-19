# SentAlign Pipeline (NLP Final Project)

Sentence alignment pipeline using LaBSE embeddings (`sentence-transformers/LaBSE`) with two-stage alignment and strict/lax evaluation on `is-en_alignment-test-set`.

## Project Structure

- `main.py`: CLI entrypoint to run the full pipeline and package outputs into `results.zip`.
- `notebooks/run_pipeline.ipynb`: Interactive notebook running the same pipeline.
- `src/`: Core modules (`dataloader.py`, `scoring.py`, `aligner.py`, `evaluate.py`, `writer.py`).
- `is-en_alignment-test-set/`: Bundled Icelandic–English alignment test set.
- `requirements.txt`: Minimal runtime dependencies for Kaggle / `pip`.

## Run on Kaggle

1. Enable **Internet** (and optionally **GPU T4/P100**) in your Kaggle Notebook settings so `LaBSE` can download from Hugging Face.
2. Run the following cells in a Kaggle Notebook:

```python
!git clone https://github.com/ChungDat/-26-27-NLP-Final-Project.git
%cd -26-27-NLP-Final-Project
!pip install -q -r requirements.txt
!python main.py
```

When finished, `results.zip` is written to both the repository root and `/kaggle/working/results.zip` (available in Kaggle's **Output** tab). It contains:

- `results.json`: Run configuration, corpus micro-averaged metrics, and per-document metrics.
- `predictions/*.txt`: Predicted sentence alignments for each document type.

## Run Locally

Using `uv`:

```bash
uv sync
uv run python main.py
```

Or with `pip`:

```bash
pip install -r requirements.txt
python main.py
```

Optional CLI flags:

```bash
python main.py --data-dir is-en_alignment-test-set --output-dir results --zip-path results.zip
```
