"""OCR scanned PDFs with the asynchronous Google Cloud Vision API.

Credentials come from the standard GOOGLE_APPLICATION_CREDENTIALS environment variable.
"""

import json
import logging
import re
from pathlib import Path

logger = logging.getLogger(__name__)

GCS_URI = re.compile(r"gs://([^/]+)/(.*)")
OUTPUT_PAGES = re.compile(r"output-(\d+)-to-\d+\.json$")


def parse_gcs_uri(uri: str) -> tuple[str, str]:
    match = GCS_URI.fullmatch(uri)
    if not match:
        raise ValueError(f"Not a gs://bucket/prefix URI: {uri}")
    return match.group(1), match.group(2)


def first_page(blob_name: str) -> int:
    """Sort key that orders Vision output files by page rather than by name."""
    match = OUTPUT_PAGES.search(blob_name)
    return int(match.group(1)) if match else 0


def response_text(payload: dict) -> str:
    """Concatenate the text of every page in one output file. Blank pages are skipped."""
    return "".join(
        page.get("fullTextAnnotation", {}).get("text", "") for page in payload["responses"]
    )


def run_ocr(
    source_uri: str, destination_uri: str, batch_size: int = 100, timeout: int = 420
) -> None:
    from google.cloud import vision

    client = vision.ImageAnnotatorClient()
    request = vision.AsyncAnnotateFileRequest(
        features=[vision.Feature(type_=vision.Feature.Type.DOCUMENT_TEXT_DETECTION)],
        input_config=vision.InputConfig(
            gcs_source=vision.GcsSource(uri=source_uri), mime_type="application/pdf"
        ),
        output_config=vision.OutputConfig(
            gcs_destination=vision.GcsDestination(uri=destination_uri), batch_size=batch_size
        ),
    )
    operation = client.async_batch_annotate_files(requests=[request])
    logger.info("Waiting for OCR of %s", source_uri)
    operation.result(timeout=timeout)


def download_text(destination_uri: str, output_dir: str | Path) -> list[Path]:
    """Write one batchN.txt per Vision output file under the destination prefix.

    Use a separate prefix per source PDF, otherwise their outputs are mixed together.
    """
    from google.cloud import storage

    bucket_name, prefix = parse_gcs_uri(destination_uri)
    blobs = storage.Client().list_blobs(bucket_name, prefix=prefix)
    outputs = sorted(
        (b for b in blobs if b.name.endswith(".json")), key=lambda b: first_page(b.name)
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for index, blob in enumerate(outputs):
        path = output_dir / f"batch{index}.txt"
        path.write_text(response_text(json.loads(blob.download_as_bytes())), encoding="utf-8")
        written.append(path)
    return written
