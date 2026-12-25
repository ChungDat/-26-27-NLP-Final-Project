from __future__ import annotations

import argparse
import re
import time
import unicodedata
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin

import requests

URLS = [
    "https://nomfoundation.org/nom-project/history-of-greater-vietnam/Fulltext/100-Tuc-bien-tu?uiLang=vn",
    "https://nomfoundation.org/nom-project/history-of-greater-vietnam/Fulltext/101-Tuc-bien-thu?uiLang=vn",
    "https://nomfoundation.org/nom-project/history-of-greater-vietnam/Fulltext/102-Ngoai-ky-toan-thu?uiLang=vn",
    "https://nomfoundation.org/nom-project/history-of-greater-vietnam/Fulltext/103-Toan-thu-bieu?uiLang=vn",
    "https://nomfoundation.org/nom-project/history-of-greater-vietnam/Fulltext/104-Toan-thu-pham-le?uiLang=vn",
    "https://nomfoundation.org/nom-project/history-of-greater-vietnam/Fulltext/105-Ky-nien-muc-luc?uiLang=vn",
    "https://nomfoundation.org/nom-project/history-of-greater-vietnam/Fulltext/106-Khao-tong-luan?uiLang=vn",
]

DEFAULT_OUTPUT = Path("eval-data/dvsktt-chi/vie/dvsktt_1.txt")
REPLACEMENT_CHAR = "\u3013"
VOID_TAGS = {
    "area",
    "base",
    "br",
    "col",
    "embed",
    "hr",
    "img",
    "input",
    "link",
    "meta",
    "param",
    "source",
    "track",
    "wbr",
}
BLOCK_SEPARATOR_TAGS = {"br", "div", "li", "td", "th", "tr"}
STRUCTURAL_TAGS = {"body", "div", "form", "table", "tbody", "tr", "td", "a"}
SENTENCE_END_RE = re.compile(r'(?<!\.)(?:[.?!](?!\.)|\.{3})["\'”’\)\]\».]*(?=\s|$)')


def _is_replaced_char(ch: str) -> bool:
    """Return True for PUA, unassigned, replacement, or variation selector chars."""
    code = ord(ch)
    if code == 0xFFFD:
        return True
    if 0xFE00 <= code <= 0xFE0F or 0xE0100 <= code <= 0xE01EF:
        return True
    return unicodedata.category(ch) in ("Co", "Cn")


def clean_text(text: str) -> str:
    """Normalize text with NFC and replace unsupported characters with U+3013."""
    normalized = unicodedata.normalize("NFC", text.strip())
    return "".join(
        REPLACEMENT_CHAR if _is_replaced_char(ch) else ch for ch in normalized
    )


class NomFulltextParser(HTMLParser):
    """Extract target translation text and pagination info from a Fulltext page."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: list[tuple[str, dict[str, str]]] = []
        self.form_action: str | None = None
        self.form_inputs: dict[str, str] = {}
        self.goto_pages: list[int] = []
        self.page_count_text: list[str] = []

        self._in_target_form = False
        self._form_depth = 0
        self._in_target_table = False
        self._table_depth = 0
        self._tr_count = 0
        self._in_third_tr = False
        self._third_tr_depth = 0
        self._br_count = 0
        self._a_depth = 0
        self._in_title_hd = False
        self._paragraphs: list[list[str]] = []
        self._current_parts: list[str] = []

    def _flush_paragraph(self) -> None:
        if self._current_parts:
            self._paragraphs.append(self._current_parts)
            self._current_parts = []

    def _has_ancestor(
        self, tag: str, attr: str, expected: str, token: bool = False
    ) -> bool:
        for t, attrs in self.stack:
            if t != tag:
                continue
            val = attrs.get(attr, "")
            if token:
                if expected in val.split():
                    return True
            elif val == expected:
                return True
        return False

    def _in_expected_container(self) -> bool:
        return (
            self._has_ancestor("body", "class", "", token=False)
            or any(t == "body" for t, _ in self.stack)
        ) and (
            self._has_ancestor("div", "id", "container")
            and self._has_ancestor("div", "id", "body")
            and self._has_ancestor("div", "id", "content")
            and self._has_ancestor("div", "class", "box", token=True)
        )

    def handle_starttag(
        self, tag: str, attrs_list: list[tuple[str, str | None]]
    ) -> None:
        tag = tag.lower()
        attrs = {k.lower(): (v or "") for k, v in attrs_list}

        if tag == "a":
            href = attrs.get("href", "")
            m = re.search(r"GotoPage\((\d+)\)", href, re.IGNORECASE)
            if m:
                self.goto_pages.append(int(m.group(1)))

        if tag == "form" and not self._in_target_form and self._in_expected_container():
            self._in_target_form = True
            self._form_depth = 1
            self.form_action = attrs.get("action", "")
        elif self._in_target_form:
            if tag in STRUCTURAL_TAGS:
                self._form_depth += 1

            if tag == "input":
                name = attrs.get("name", "")
                if name:
                    self.form_inputs[name] = attrs.get("value", "")

            if (
                tag == "p"
                and "title_hd" in attrs.get("class", "").split()
                and not self._in_target_table
            ):
                self._in_title_hd = True

            if tag == "table" and not self._in_target_table:
                self._in_target_table = True
                self._in_title_hd = False
                self._table_depth = 1
                self._tr_count = 0
            elif self._in_target_table:
                if tag in STRUCTURAL_TAGS:
                    self._table_depth += 1

                if tag == "tr" and not self._in_third_tr:
                    # Count direct <tr> rows (either directly under <table> or under <tbody>)
                    parent_tag = self.stack[-1][0] if self.stack else ""
                    if parent_tag in ("table", "tbody"):
                        self._tr_count += 1
                        if self._tr_count == 3:
                            self._in_third_tr = True
                            self._third_tr_depth = 1
                            self._br_count = 0
                            self._a_depth = 0
                elif self._in_third_tr:
                    if tag in STRUCTURAL_TAGS:
                        self._third_tr_depth += 1

                    if tag == "br":
                        self._br_count += 1
                        if self._br_count > 2 and self._a_depth == 0:
                            self._current_parts.append(" ")
                    elif self._br_count >= 2:
                        if tag == "a":
                            if self._a_depth == 0:
                                self._current_parts.append(" ")
                            self._a_depth += 1
                        elif self._a_depth == 0:
                            if tag == "p":
                                self._flush_paragraph()
                            elif tag in BLOCK_SEPARATOR_TAGS:
                                self._current_parts.append(" ")

        if tag in STRUCTURAL_TAGS:
            self.stack.append((tag, attrs))

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag == "p":
            self._in_title_hd = False
            if self._in_third_tr and self._br_count >= 2 and self._a_depth == 0:
                self._flush_paragraph()
            return

        if tag not in STRUCTURAL_TAGS:
            if (
                self._in_third_tr
                and self._br_count >= 2
                and self._a_depth == 0
                and tag in BLOCK_SEPARATOR_TAGS
            ):
                self._current_parts.append(" ")
            return

        if not any(t == tag for t, _ in self.stack):
            return

        while self.stack:
            popped_tag, _ = self.stack.pop()

            if self._in_third_tr:
                if popped_tag == "a" and self._a_depth > 0:
                    self._a_depth -= 1
                elif (
                    self._br_count >= 2
                    and self._a_depth == 0
                    and popped_tag in BLOCK_SEPARATOR_TAGS
                ):
                    self._current_parts.append(" ")

                self._third_tr_depth -= 1
                if self._third_tr_depth <= 0:
                    self._flush_paragraph()
                    self._in_third_tr = False

            if self._in_target_table:
                self._table_depth -= 1
                if self._table_depth <= 0:
                    self._in_target_table = False

            if self._in_target_form:
                self._form_depth -= 1
                if self._form_depth <= 0:
                    self._in_target_form = False

            if popped_tag == tag:
                break

    def handle_data(self, data: str) -> None:
        if self._in_title_hd:
            self.page_count_text.append(data)
        if self._in_third_tr and self._br_count >= 2 and self._a_depth == 0:
            self._current_parts.append(data)

    @property
    def total_pages(self) -> int:
        joined = "".join(self.page_count_text)
        m = re.search(r"\[\s*(\d+)\s*trang\s*\]", joined, re.IGNORECASE)
        if m:
            return int(m.group(1))
        if self.goto_pages:
            return max(self.goto_pages) + 1
        return 1

    @staticmethod
    def _normalize_fragment(raw: str) -> str:
        # Remove stray C0/C1 control characters (e.g., U+009D from legacy encoding)
        # while keeping standard whitespace for normalization.
        cleaned = "".join(
            ch
            for ch in raw
            if unicodedata.category(ch) != "Cc" or ch in ("\t", "\n", "\r")
        )
        collapsed = re.sub(r"\s+", " ", cleaned).strip()
        # Clean stray spaces before punctuation introduced by removing inline <a> footnotes
        return re.sub(r"\s+([.,;:?!])", r"\1", collapsed)

    @property
    def extracted_paragraphs(self) -> list[str]:
        all_parts = list(self._paragraphs)
        if self._current_parts:
            all_parts.append(self._current_parts)
        paragraphs: list[str] = []
        for parts in all_parts:
            text = self._normalize_fragment("".join(parts))
            if text:
                paragraphs.append(text)
        return paragraphs

    @property
    def extracted_text(self) -> str:
        return "\n".join(self.extracted_paragraphs)


def split_sentences(text: str) -> list[str]:
    """Split text into sentences by '.', '?', '!' while keeping ending punctuation."""
    if not text:
        return []

    sentences: list[str] = []
    start = 0
    for match in SENTENCE_END_RE.finditer(text):
        end = match.end()
        # Do not split ellipsis ("...") inside a sentence unless it is at the end
        if match.group(0).startswith("...") and end < len(text):
            continue
        segment = clean_text(text[start:end])
        if segment:
            sentences.append(segment)
        start = end

    trailing = clean_text(text[start:])
    if trailing:
        sentences.append(trailing)
    return sentences


def fetch_page(
    session: requests.Session,
    url: str,
    page_idx: int,
    form_action: str | None = None,
    form_inputs: dict[str, str] | None = None,
) -> str:
    """Fetch a single page (page_idx=0 via GET, page_idx>0 via multipart POST)."""
    if page_idx == 0:
        resp = session.get(url, timeout=30)
    else:
        target_url = urljoin(url, form_action) if form_action else url
        payload = dict(form_inputs or {})
        payload["curPg"] = str(page_idx)
        multipart = {k: (None, v) for k, v in payload.items()}
        resp = session.post(target_url, files=multipart, timeout=30)
    resp.raise_for_status()
    if not resp.encoding or resp.encoding.lower() in ("iso-8859-1", "latin-1"):
        resp.encoding = "utf-8"
    return resp.text


def crawl_section(
    session: requests.Session,
    url: str,
    delay: float = 0.2,
    max_pages: int | None = None,
) -> list[str]:
    """Crawl all pages of one section URL and return extracted sentence lines."""
    html_0 = fetch_page(session, url, 0)
    parser_0 = NomFulltextParser()
    parser_0.feed(html_0)
    parser_0.close()

    total_pages = parser_0.total_pages
    if max_pages is not None:
        total_pages = min(total_pages, max_pages)

    lines: list[str] = []
    for para in parser_0.extracted_paragraphs:
        lines.extend(split_sentences(para))
    print(f"  [1/{total_pages}] {len(lines)} sentences")

    for page_idx in range(1, total_pages):
        if delay > 0:
            time.sleep(delay)
        html_p = fetch_page(
            session,
            url,
            page_idx,
            form_action=parser_0.form_action,
            form_inputs=parser_0.form_inputs,
        )
        parser_p = NomFulltextParser()
        parser_p.feed(html_p)
        parser_p.close()
        page_lines: list[str] = []
        for para in parser_p.extracted_paragraphs:
            page_lines.extend(split_sentences(para))
        lines.extend(page_lines)
        print(f"  [{page_idx + 1}/{total_pages}] {len(page_lines)} sentences")

    return lines


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Crawl DVSKTT Quyển thủ Vietnamese translation from nomfoundation.org."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output text file path.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.2,
        help="Delay in seconds between page requests.",
    )
    parser.add_argument(
        "--only-first-page",
        action="store_true",
        help="Test mode: crawl only page 1 of the first URL and print output.",
    )
    args = parser.parse_args()

    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            )
        }
    )

    if args.only_first_page:
        lines = crawl_section(session, URLS[0], delay=args.delay, max_pages=1)
        print("\n--- Extracted sample ---")
        for i, line in enumerate(lines, 1):
            print(f"{i}: {line}")
        return

    all_lines: list[str] = []
    for idx, url in enumerate(URLS, 1):
        print(f"[{idx}/{len(URLS)}] Crawling {url}")
        section_lines = crawl_section(session, url, delay=args.delay)
        all_lines.extend(section_lines)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(all_lines) + "\n", encoding="utf-8")
    print(f"\nSaved {len(all_lines)} sentences to {args.output}")


if __name__ == "__main__":
    main()
