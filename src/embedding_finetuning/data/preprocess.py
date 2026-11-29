"""Clean OCR output.

Legal documents number every line, and OCR reads those numbers as lines of their own.
"""

import re
from collections.abc import Iterable
from pathlib import Path

NUMBER_ONLY_LINE = re.compile(r"^\d+$")


def remove_number_lines(lines: Iterable[str]) -> list[str]:
    return [line for line in lines if not NUMBER_ONLY_LINE.match(line)]


def clean_file(input_path: str | Path, output_path: str | Path) -> tuple[int, int]:
    """Clean one text file and return (lines read, lines kept)."""
    with open(input_path, encoding="utf-8") as f:
        lines = f.readlines()
    kept = remove_number_lines(lines)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.writelines(kept)
    return len(lines), len(kept)
