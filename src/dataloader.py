from __future__ import annotations

import unicodedata
from collections import defaultdict
from pathlib import Path


def _normalize_text(text: str):
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\xa0", " ")
    return text


def _parse_alignment(text: str) -> tuple[list[int], list[int]]:
    left, right = text.split(":", 1)

    list1 = [int(x.strip()) for x in left.strip("[]").split(",") if x.strip()]

    list2 = [int(x.strip()) for x in right.strip("[]").split(",") if x.strip()]

    return list1, list2


class IsEnDataLoader:
    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        self.types = list({f.name.split("-")[0] for f in self.directory.glob("*.txt")})
        self.sources: dict[str, list[str]] = defaultdict(list)
        self.targets: dict[str, list[str]] = defaultdict(list)
        self.alignments: dict[str, list[dict[str, list[int]]]] = defaultdict(list)
        self._load_data()

    def _load_data(self):
        if self.directory.exists():
            for type in self.types:
                source_file = self.directory / (type + "-en.txt")
                target_file = self.directory / (type + "-is.txt")
                alignment_file = self.directory / (type + "-alignments.txt")

                with open(source_file, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.rstrip("\n").strip()
                        self.sources[type].append(_normalize_text(line).split("\t")[1])

                with open(target_file, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.rstrip("\n").strip()
                        self.targets[type].append(_normalize_text(line).split("\t")[1])

                with open(alignment_file, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.rstrip("\n").strip()
                        source_indices, target_indices = _parse_alignment(line)
                        self.alignments[type].append(
                            {"source": source_indices, "target": target_indices}
                        )
        else:
            raise FileNotFoundError(f"Can't find {self.directory} directory.")


if __name__ == "__main__":
    dataloader = IsEnDataLoader("is-en_alignment-test-set")
    dataloader._load_data()
    print(dataloader.alignments)
