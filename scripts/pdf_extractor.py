"""
PDF extraction pipeline for MutualFund-LLM.

This module reads PDF files from `data/raw/pdfs/`, extracts text from every page,
and writes text outputs to `data/processed/`.
"""

import logging
from pathlib import Path
from typing import List

from pypdf import PdfReader


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def extract_text_from_pdf(pdf_path: Path) -> str:
    """Extract text from a PDF file using pypdf."""
    reader = PdfReader(str(pdf_path))
    pages: List[str] = []

    for page_number, page in enumerate(reader.pages, start=1):
        try:
            page_text = page.extract_text() or ""
            pages.append(page_text)
        except Exception as error:
            logger.warning(
                "Unable to extract page %s from %s: %s",
                page_number,
                pdf_path,
                error,
            )

    return "\n\n".join(pages).strip()


def write_text(output_path: Path, text: str) -> None:
    """Write extracted text to a text file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text, encoding="utf-8")
    logger.info("Wrote extracted text to %s", output_path)


def extract_pdfs(input_dir: Path, output_dir: Path) -> None:
    """Extract all PDF files in the input directory to text files."""
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    pdf_files = list(input_dir.glob("*.pdf"))
    success: List[str] = []
    failures: List[str] = []

    for pdf_path in pdf_files:
        try:
            logger.info("Processing PDF: %s", pdf_path)
            extracted_text = extract_text_from_pdf(pdf_path)
            if not extracted_text:
                raise ValueError("No text could be extracted from PDF")

            output_path = output_dir / f"{pdf_path.stem}.txt"
            write_text(output_path, extracted_text)
            success.append(pdf_path.name)
            print(f"Extracted: {output_path.name}")
        except Exception as error:
            logger.error("Failed to extract %s: %s", pdf_path, error)
            print(f"Failed: {pdf_path.name}")
            failures.append(pdf_path.name)

    print("\nExtraction Summary")
    print("------------------")
    print(f"Extracted: {len(success)}")
    print(f"Failed: {len(failures)}")
    if failures:
        print("Failures:")
        for filename in failures:
            print(f" - {filename}")


def main() -> None:
    """Run PDF extraction for the dataset."""
    repo_root = Path(__file__).resolve().parents[1]
    input_dir = repo_root / "data" / "raw" / "pdfs"
    output_dir = repo_root / "data" / "processed"

    if not input_dir.exists():
        logger.error("PDF input directory not found: %s", input_dir)
        raise SystemExit(1)

    extract_pdfs(input_dir, output_dir)


if __name__ == "__main__":
    main()
