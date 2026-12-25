from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from src.heuristics import get_heuristic, list_heuristics
from src.writer import read_alignments_txt

DEFAULT_SINO_DIR = "eval-data/dvsktt-sino/sino"
DEFAULT_VIE_DIR = "eval-data/dvsktt-sino/vie"
DEFAULT_GOLD_DIR = "eval-data/dvsktt-sino/gold"


def _read_lines(path: Path) -> list[str]:
    """Read a text file into a 0-indexed list of lines without trailing newlines."""
    return path.read_text(encoding="utf-8").splitlines()


def _save_gold(gold_path: Path, alignments: list[dict[str, list[int]]]) -> None:
    """Persist confirmed alignments in `[src]:[tgt]` format."""
    gold_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{item['source']}:{item['target']}\n" for item in alignments]
    gold_path.write_text("".join(lines), encoding="utf-8")


def _next_cursors(
    alignments: list[dict[str, list[int]]],
) -> tuple[int, int]:
    """Compute the next unaligned 0-based source and target indices."""
    next_src = (
        max((idx for item in alignments for idx in item["source"]), default=-1) + 1
    )
    next_tgt = (
        max((idx for item in alignments for idx in item["target"]), default=-1) + 1
    )
    return next_src, next_tgt


def _make_candidate(cursor: int, total: int) -> list[int]:
    """Return `[cursor]` if within bounds, otherwise `[]`."""
    return [cursor] if cursor < total else []


@st.cache_resource
def _load_heuristic(name: str):
    """Cache the instantiated scoring heuristic (and its underlying model)."""
    return get_heuristic(name)


@st.cache_data(show_spinner=False)
def _compute_score(
    heuristic_name: str,
    source_texts: tuple[str, ...],
    target_texts: tuple[str, ...],
) -> float:
    """Compute and cache similarity score for a pair of sentence tuples."""
    heuristic = _load_heuristic(heuristic_name)
    return heuristic.score(source_texts, target_texts)


def _format_indices(indices: list[int], lines: list[str]) -> str:
    """Format a list of 0-indexed lines for display."""
    if not indices:
        return "_(empty — null alignment)_"
    return "\n\n".join(f"**`[{idx}]`** {lines[idx]}" for idx in indices)


def _init_file_state(
    state_key: str,
    gold_path: Path,
    n_src: int,
    n_tgt: int,
) -> dict[str, Any]:
    """Initialize or return per-file annotation state from disk."""
    if (
        "file_state_key" not in st.session_state
        or st.session_state.file_state_key != state_key
    ):
        confirmed: list[dict[str, list[int]]] = []
        if gold_path.is_file() and gold_path.stat().st_size > 0:
            confirmed = read_alignments_txt(gold_path)

        src_cursor, tgt_cursor = _next_cursors(confirmed)
        st.session_state.file_state_key = state_key
        st.session_state.confirmed = confirmed
        st.session_state.src_cursor = src_cursor
        st.session_state.tgt_cursor = tgt_cursor
        st.session_state.current_src = _make_candidate(src_cursor, n_src)
        st.session_state.current_tgt = _make_candidate(tgt_cursor, n_tgt)

    return st.session_state


def _next_unaligned_index(current: list[int], cursor: int) -> int:
    """Return the next index to append for the given side."""
    return (max(current) + 1) if current else cursor


def _reset_current_from_cursors(n_src: int, n_tgt: int) -> None:
    """Reset active alignment pair from current cursors."""
    st.session_state.current_src = _make_candidate(st.session_state.src_cursor, n_src)
    st.session_state.current_tgt = _make_candidate(st.session_state.tgt_cursor, n_tgt)


def main() -> None:
    st.set_page_config(page_title="Gold Alignment Annotator", layout="wide")
    st.title("Gold Sentence Alignment Annotator")

    with st.sidebar:
        st.header("Dataset & Scoring")
        sino_dir = Path(st.text_input("Source (Sino) dir", value=DEFAULT_SINO_DIR))
        vie_dir = Path(st.text_input("Target (Vie) dir", value=DEFAULT_VIE_DIR))
        gold_dir = Path(st.text_input("Gold output dir", value=DEFAULT_GOLD_DIR))

        if not sino_dir.is_dir() or not vie_dir.is_dir():
            st.error("Source or Target directory does not exist.")
            return

        sino_files = {p.name for p in sino_dir.glob("*.txt") if p.is_file()}
        vie_files = {p.name for p in vie_dir.glob("*.txt") if p.is_file()}
        matching_files = sorted(sino_files & vie_files)

        if not matching_files:
            st.warning("No matching .txt files found in both directories.")
            return

        selected_file = st.selectbox("File", options=matching_files)
        heuristic_name = st.selectbox("Similarity Heuristic", options=list_heuristics())

    src_path = sino_dir / selected_file
    tgt_path = vie_dir / selected_file
    gold_path = gold_dir / selected_file

    src_lines = _read_lines(src_path)
    tgt_lines = _read_lines(tgt_path)
    n_src = len(src_lines)
    n_tgt = len(tgt_lines)

    state_key = f"{src_path.resolve()}::{tgt_path.resolve()}::{gold_path.resolve()}"
    _init_file_state(state_key, gold_path, n_src, n_tgt)

    confirmed: list[dict[str, list[int]]] = st.session_state.confirmed
    current_src: list[int] = st.session_state.current_src
    current_tgt: list[int] = st.session_state.current_tgt
    src_cursor: int = st.session_state.src_cursor
    tgt_cursor: int = st.session_state.tgt_cursor

    with st.sidebar:
        st.divider()
        st.subheader("Progress")
        st.metric("Confirmed Alignments", len(confirmed))
        st.progress(min(src_cursor / max(n_src, 1), 1.0), text=f"Source: {src_cursor}/{n_src}")
        st.progress(min(tgt_cursor / max(n_tgt, 1), 1.0), text=f"Target: {tgt_cursor}/{n_tgt}")
        st.caption(f"Saving to `{gold_path}`")

    is_finished = not current_src and not current_tgt and src_cursor >= n_src and tgt_cursor >= n_tgt

    if is_finished:
        st.success(f"All lines in `{selected_file}` have been aligned!")
    else:
        cur_src_texts = tuple(src_lines[i] for i in current_src)
        cur_tgt_texts = tuple(tgt_lines[i] for i in current_tgt)
        cur_score = _compute_score(heuristic_name, cur_src_texts, cur_tgt_texts)

        next_src_idx = _next_unaligned_index(current_src, src_cursor)
        next_tgt_idx = _next_unaligned_index(current_tgt, tgt_cursor)
        can_add_src = next_src_idx < n_src
        can_add_tgt = next_tgt_idx < n_tgt
        can_remove_src = bool(current_src) and bool(current_tgt)
        can_remove_tgt = bool(current_tgt) and bool(current_src)

        # Header & score bar
        m_col1, m_col2, m_col3 = st.columns([2, 2, 1])
        m_col1.markdown(f"**Current Alignment:** `{current_src}:{current_tgt}`")
        m_col2.markdown(f"**{heuristic_name} Similarity:** `{cur_score:.4f}`")
        with m_col3:
            if st.button("Confirm & Next", type="primary", use_container_width=True):
                confirmed.append(
                    {"source": list(current_src), "target": list(current_tgt)}
                )
                _save_gold(gold_path, confirmed)
                st.session_state.src_cursor, st.session_state.tgt_cursor = _next_cursors(
                    confirmed
                )
                _reset_current_from_cursors(n_src, n_tgt)
                st.rerun()

        # Side-by-side current lines
        col_src, col_tgt = st.columns(2)
        with col_src:
            st.subheader(f"Source (Sino) — {selected_file}")
            with st.container(border=True):
                st.markdown(_format_indices(current_src, src_lines))
            b1, b2 = st.columns(2)
            with b1:
                if st.button(
                    "+1 Source",
                    disabled=not can_add_src,
                    use_container_width=True,
                ):
                    current_src.append(next_src_idx)
                    st.rerun()
            with b2:
                if st.button(
                    "-1 Source (null / pop)",
                    disabled=not can_remove_src,
                    use_container_width=True,
                ):
                    current_src.pop()
                    st.rerun()

        with col_tgt:
            st.subheader(f"Target (Vie) — {selected_file}")
            with st.container(border=True):
                st.markdown(_format_indices(current_tgt, tgt_lines))
            b1, b2 = st.columns(2)
            with b1:
                if st.button(
                    "+1 Target",
                    disabled=not can_add_tgt,
                    use_container_width=True,
                ):
                    current_tgt.append(next_tgt_idx)
                    st.rerun()
            with b2:
                if st.button(
                    "-1 Target (null / pop)",
                    disabled=not can_remove_tgt,
                    use_container_width=True,
                ):
                    current_tgt.pop()
                    st.rerun()

        # Live Lookahead / Preview Section
        st.divider()
        st.subheader("Live Lookahead Preview")
        p_col1, p_col2, p_col3 = st.columns(3)

        with p_col1:
            with st.container(border=True):
                st.markdown("**If `+1 Source`**")
                if can_add_src:
                    cand_src = current_src + [next_src_idx]
                    cand_score = _compute_score(
                        heuristic_name,
                        tuple(src_lines[i] for i in cand_src),
                        cur_tgt_texts,
                    )
                    st.metric(
                        f"{cand_src}:{current_tgt}",
                        f"{cand_score:.4f}",
                        delta=f"{cand_score - cur_score:+.4f}",
                    )
                    st.caption(f"**`[{next_src_idx}]`** {src_lines[next_src_idx]}")
                else:
                    st.caption("No more source lines.")

        with p_col2:
            with st.container(border=True):
                st.markdown("**If `+1 Target`**")
                if can_add_tgt:
                    cand_tgt = current_tgt + [next_tgt_idx]
                    cand_score = _compute_score(
                        heuristic_name,
                        cur_src_texts,
                        tuple(tgt_lines[i] for i in cand_tgt),
                    )
                    st.metric(
                        f"{current_src}:{cand_tgt}",
                        f"{cand_score:.4f}",
                        delta=f"{cand_score - cur_score:+.4f}",
                    )
                    st.caption(f"**`[{next_tgt_idx}]`** {tgt_lines[next_tgt_idx]}")
                else:
                    st.caption("No more target lines.")

        with p_col3:
            with st.container(border=True):
                st.markdown("**If `+1 Both`**")
                if can_add_src and can_add_tgt:
                    cand_src = current_src + [next_src_idx]
                    cand_tgt = current_tgt + [next_tgt_idx]
                    cand_score = _compute_score(
                        heuristic_name,
                        tuple(src_lines[i] for i in cand_src),
                        tuple(tgt_lines[i] for i in cand_tgt),
                    )
                    st.metric(
                        f"{cand_src}:{cand_tgt}",
                        f"{cand_score:.4f}",
                        delta=f"{cand_score - cur_score:+.4f}",
                    )
                    st.caption(
                        f"**`[{next_src_idx}]`** {src_lines[next_src_idx]}\n\n"
                        f"**`[{next_tgt_idx}]`** {tgt_lines[next_tgt_idx]}"
                    )
                else:
                    st.caption("Need both source and target lines.")

    # Undo & History / Upcoming Context
    st.divider()
    u_col1, _ = st.columns([1, 4])
    with u_col1:
        if st.button("Undo Last", disabled=not confirmed, use_container_width=True):
            confirmed.pop()
            _save_gold(gold_path, confirmed)
            st.session_state.src_cursor, st.session_state.tgt_cursor = _next_cursors(
                confirmed
            )
            _reset_current_from_cursors(n_src, n_tgt)
            st.rerun()

    tab_upcoming, tab_history = st.tabs(["Upcoming Lines (0-indexed)", "Confirmed Alignments"])

    with tab_upcoming:
        up_src, up_tgt = st.columns(2)
        next_src_start = _next_unaligned_index(current_src, src_cursor)
        next_tgt_start = _next_unaligned_index(current_tgt, tgt_cursor)
        with up_src:
            st.markdown("**Upcoming Source Lines**")
            for idx in range(next_src_start, min(next_src_start + 10, n_src)):
                st.markdown(f"`[{idx}]` {src_lines[idx]}")
        with up_tgt:
            st.markdown("**Upcoming Target Lines**")
            for idx in range(next_tgt_start, min(next_tgt_start + 10, n_tgt)):
                st.markdown(f"`[{idx}]` {tgt_lines[idx]}")

    with tab_history:
        if not confirmed:
            st.caption("No confirmed alignments yet.")
        else:
            for pos in range(len(confirmed) - 1, -1, -1):
                item = confirmed[pos]
                src_ids = item["source"]
                tgt_ids = item["target"]
                src_preview = " ".join(src_lines[i] for i in src_ids) if src_ids else "(null)"
                tgt_preview = " ".join(tgt_lines[i] for i in tgt_ids) if tgt_ids else "(null)"
                h_col1, h_col2 = st.columns([5, 1])
                with h_col1:
                    st.markdown(
                        f"**#{pos}** `{src_ids}:{tgt_ids}` — "
                        f"**S:** {src_preview[:100]} | **T:** {tgt_preview[:100]}"
                    )
                with h_col2:
                    if st.button("Roll back here", key=f"rollback_{pos}", use_container_width=True):
                        del confirmed[pos:]
                        _save_gold(gold_path, confirmed)
                        st.session_state.src_cursor, st.session_state.tgt_cursor = (
                            _next_cursors(confirmed)
                        )
                        _reset_current_from_cursors(n_src, n_tgt)
                        st.rerun()


if __name__ == "__main__":
    main()
