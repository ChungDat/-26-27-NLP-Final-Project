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


class BaseDataLoader:
    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        self.types = []
        self.source_lang = ""
        self.target_lang = ""
        self.sources: dict[str, list[str]] = defaultdict(list)
        self.targets: dict[str, list[str]] = defaultdict(list)
        self.alignments: dict[str, list[dict[str, list[int]]]] = defaultdict(list)


class EngIslDataLoader(BaseDataLoader):
    def __init__(self, directory: str | Path):
        super().__init__(directory)
        self.types = [
            "es_1",
            "n_1",
            "n_2",
            "n_3",
            "s_1",
            "s_2",
            "s_3",
            "t_1",
            "t_2",
            "u_1",
        ]
        self.source_lang = "eng"
        self.target_lang = "isl"
        self._load_data()

    def _load_data(self):
        if self.directory.exists():
            for type in self.types:
                source_file = self.directory / self.source_lang / (type + ".txt")
                target_file = self.directory / self.target_lang / (type + ".txt")
                alignment_file = self.directory / "gold" / (type + ".txt")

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


class DeuFraDataLoader(BaseDataLoader):
    def __init__(self, directory: str | Path):
        super().__init__(directory)
        self.types = ["test0", "test1", "test2", "test3", "test4", "test5", "test6"]
        self.source_lang = "deu"
        self.target_lang = "fra"
        self._load_data()

    def _load_data(self):
        if self.directory.exists():
            for type in self.types:
                source_file = self.directory / self.source_lang / (type + ".txt")
                target_file = self.directory / self.target_lang / (type + ".txt")
                alignment_file = self.directory / "gold" / (type + ".txt")

                with open(source_file, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.rstrip("\n").strip()
                        self.sources[type].append(_normalize_text(line))

                with open(target_file, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.rstrip("\n").strip()
                        self.targets[type].append(_normalize_text(line))

                with open(alignment_file, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.rstrip("\n").strip()
                        source_indices, target_indices = _parse_alignment(line)
                        self.alignments[type].append(
                            {"source": source_indices, "target": target_indices}
                        )
        else:
            raise FileNotFoundError(f"Can't find {self.directory} directory.")


class ChiSinoDataLoader(BaseDataLoader):
    def __init__(self, directory: str | Path):
        super().__init__(directory)
        self.types = ["dvsktt_1"]
        self.source_lang = "chi"
        self.target_lang = "sino"
        self._load_data()

    def _load_data(self):
        if self.directory.exists():
            for type in self.types:
                source_file = self.directory / self.source_lang / (type + ".txt")
                target_file = self.directory / self.target_lang / (type + ".txt")
                alignment_file = self.directory / "gold-sino" / (type + ".txt")

                with open(source_file, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.rstrip("\n").strip()
                        self.sources[type].append(_normalize_text(line))

                with open(target_file, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.rstrip("\n").strip()
                        self.targets[type].append(_normalize_text(line))

                with open(alignment_file, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.rstrip("\n").strip()
                        source_indices, target_indices = _parse_alignment(line)
                        self.alignments[type].append(
                            {"source": source_indices, "target": target_indices}
                        )
        else:
            raise FileNotFoundError(f"Can't find {self.directory} directory.")


# class ChiVieDataLoader(BaseDataLoader):
#     def __init__(self, directory: str | Path):
#         super().__init__(directory)
#         self.types = ["dvsktt_1"]
#         self.source_lang = "chi"
#         self.target_lang = "vie"
#         self._load_data()

#     def _load_data(self):
#         if self.directory.exists():
#             for type in self.types:
#                 source_file = self.directory / self.source_lang / (type + ".txt")
#                 target_file = self.directory / self.target_lang / (type + ".txt")
#                 alignment_file = self.directory / "gold-vie" / (type + ".txt")

#                 with open(source_file, "r", encoding="utf-8") as f:
#                     for line in f:
#                         line = line.rstrip("\n").strip()
#                         self.sources[type].append(_normalize_text(line))

#                 with open(target_file, "r", encoding="utf-8") as f:
#                     for line in f:
#                         line = line.rstrip("\n").strip()
#                         self.targets[type].append(_normalize_text(line))

#                 with open(alignment_file, "r", encoding="utf-8") as f:
#                     for line in f:
#                         line = line.rstrip("\n").strip()
#                         source_indices, target_indices = _parse_alignment(line)
#                         self.alignments[type].append(
#                             {"source": source_indices, "target": target_indices}
#                         )
#         else:
#             raise FileNotFoundError(f"Can't find {self.directory} directory.")


if __name__ == "__main__":
    # end_isl_dataloader = EngIslDataLoader(Path("eval-data/parice"))
    # deu_fra_dataloader = DeuFraDataLoader(Path("eval-data/bleualign"))
    chi_sino_dataloader = ChiSinoDataLoader(Path("eval-data/dvsktt"))
    # chi_vie_dataloader = ChiVieDataLoader(Path("eval-data/dvsktt"))
    print(chi_sino_dataloader.alignments)
