"""
AMFI scraper for MutualFund-LLM.

This module downloads educational pages from AMFI, cleans HTML content,
removes navigation elements, and saves the extracted text into
`data/raw/html/`.
"""

import logging
import os
import re
from pathlib import Path
from typing import Dict, List

import requests
from bs4 import BeautifulSoup

from scripts.collect_links import AMFI_URLS


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

HEADERS: Dict[str, str] = {
    "User-Agent": "Mozilla/5.0",
}


def clean_html(html: str) -> str:
    """Remove non-content HTML and return cleaned text."""
    soup = BeautifulSoup(html, "html.parser")

    for tag_name in ["script", "style", "nav", "header", "footer"]:
        for tag in soup.find_all(tag_name):
            tag.decompose()

    # Extract visible text only
    text = soup.get_text(separator="\n", strip=True)
    text = re.sub(r"\n{2,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def save_text(content: str, output_path: Path) -> None:
    """Save cleaned text content to a file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")
    logger.info("Saved: %s", output_path)


def fetch_url(url: str) -> str:
    """Fetch HTML content for a given URL."""
    response = requests.get(url, headers=HEADERS, timeout=20)
    response.raise_for_status()
    return response.text


def key_to_filename(key: str) -> str:
    """Convert a dictionary key into a safe file name."""
    filename = re.sub(r"[^a-z0-9_]+", "_", key.lower()).strip("_")
    return f"{filename}.txt"


def download_amfi_pages(output_dir: Path) -> None:
    """Download all AMFI pages configured in AMFI_URLS."""
    success: List[str] = []
    failures: List[str] = []

    for key, url in AMFI_URLS.items():
        try:
            logger.info("Downloading %s from %s", key, url)
            html = fetch_url(url)
            cleaned_text = clean_html(html)
            if not cleaned_text:
                raise ValueError("No readable content extracted")

            output_path = output_dir / key_to_filename(key)
            save_text(cleaned_text, output_path)
            success.append(key)
            print(f"Downloaded: {output_path.name}")
        except Exception as error:
            logger.error("Failed to download %s: %s", key, error)
            print(f"Failed: {key}")
            failures.append(key)

    print("\nDownload Summary")
    print("---------------")
    print(f"Successful: {len(success)}")
    print(f"Failed: {len(failures)}")
    if failures:
        print("Failures:")
        for key in failures:
            print(f" - {key}")


def main() -> None:
    """Run the AMFI scraper and save page text."""
    repo_root = Path(__file__).resolve().parents[1]
    output_dir = repo_root / "data" / "raw" / "html"
    output_dir.mkdir(parents=True, exist_ok=True)

    download_amfi_pages(output_dir)


if __name__ == "__main__":
    main()
