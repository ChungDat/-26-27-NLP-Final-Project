import unicodedata
from pathlib import Path

DOCUMENTS = [
    ("DVSKTT-1 Quyen thu", "dvsktt_1"),
    ("DVSKTT-2 Ngoai ky toan thu", "dvsktt_2"),
    ("DVSKTT-3 Ban ky toan thu", "dvsktt_3"),
    ("DVSKTT-4 Ban ky thuc luc", "dvsktt_4"),
    ("DVSKTT-5 Ban ky tuc bien", "dvsktt_5"),
]

ROOT_DIRECTORY = Path("nomnaocr/Raw")
CHI_OUTPUT_DIR = Path("eval-data/dvsktt-chi/chi")
SINO_OUTPUT_DIR = Path("eval-data/dvsktt-sino/sino")
REPLACEMENT_CHAR = "\u3013"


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


def main():
    CHI_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SINO_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for doc_name, slug in DOCUMENTS:
        translation_path = ROOT_DIRECTORY / doc_name / "translation.txt"
        if not translation_path.exists():
            raise FileNotFoundError(f"Missing translation file: {translation_path}")

        chi_lines: list[str] = []
        sino_lines: list[str] = []

        with open(translation_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\r\n")
                if not line.strip():
                    continue
                parts = line.split("\t")
                if len(parts) < 2:
                    continue
                chi_lines.append(clean_text(parts[0]))
                sino_lines.append(clean_text(parts[1]))

        (CHI_OUTPUT_DIR / f"{slug}.txt").write_text(
            "\n".join(chi_lines) + "\n", encoding="utf-8"
        )
        (SINO_OUTPUT_DIR / f"{slug}.txt").write_text(
            "\n".join(sino_lines) + "\n", encoding="utf-8"
        )
        print(f"{doc_name} -> {slug}.txt ({len(chi_lines)} lines)")


if __name__ == "__main__":
    main()
