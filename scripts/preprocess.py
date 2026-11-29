"""Remove number-only lines from OCR text files.

python scripts/preprocess.py data/processed/batch1.txt --output-dir outputs/data/clean
"""

import argparse
from pathlib import Path

from embedding_finetuning.data.preprocess import clean_file


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    for source in map(Path, args.inputs):
        target = Path(args.output_dir) / source.name
        if target.resolve() == source.resolve():
            parser.error(f"Refusing to overwrite input file {source}")
        read, kept = clean_file(source, target)
        print(f"{source} -> {target}: kept {kept} of {read} lines")


if __name__ == "__main__":
    main()
