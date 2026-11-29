"""OCR a scanned PDF stored in Google Cloud Storage and download the text.

python scripts/ocr.py --source gs://BUCKET/doc.pdf --destination gs://BUCKET/ocr/doc/
    --output-dir outputs/data/ocr/doc
"""

import argparse

from embedding_finetuning.data.ocr import download_text, run_ocr
from embedding_finetuning.utils.logging import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--source", required=True, help="gs:// URI of the PDF")
    parser.add_argument("--destination", required=True, help="gs:// prefix, one per PDF")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--timeout", type=int, default=420)
    args = parser.parse_args()
    setup_logging()
    run_ocr(args.source, args.destination, timeout=args.timeout)
    for path in download_text(args.destination, args.output_dir):
        print(path)


if __name__ == "__main__":
    main()
