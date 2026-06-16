"""
Scan the dataset and report statistics for the raw corpus.

The script counts PDFs, text files, total documents, word counts,
character counts, and total size for files located under data/raw.
"""

import logging
from pathlib import Path
from typing import Dict


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def collect_file_statistics(raw_dir: Path) -> Dict[str, int]:
    """Collect statistics for files inside the raw dataset directory."""
    stats = {
        "pdf_files": 0,
        "txt_files": 0,
        "total_documents": 0,
        "total_words": 0,
        "total_characters": 0,
        "total_size_bytes": 0,
    }

    for path in raw_dir.rglob("*"):
        if not path.is_file():
            continue

        try:
            stats["total_size_bytes"] += path.stat().st_size
        except OSError as error:
            logger.warning("Unable to read size for %s: %s", path, error)
            continue

        suffix = path.suffix.lower()
        if suffix == ".pdf":
            stats["pdf_files"] += 1
        elif suffix == ".txt":
            stats["txt_files"] += 1
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
                stats["total_words"] += len(text.split())
                stats["total_characters"] += len(text)
            except OSError as error:
                logger.warning("Unable to read text file %s: %s", path, error)
        else:
            continue

    stats["total_documents"] = stats["pdf_files"] + stats["txt_files"]
    return stats


def format_size(size_bytes: int) -> str:
    """Format bytes into a human-readable MB string."""
    return f"{size_bytes / (1024 * 1024):.2f} MB"


def print_report(stats: Dict[str, int]) -> None:
    """Print a formatted dataset report."""
    print("Dataset Report")
    print("--------------")
    print(f"PDF Files: {stats['pdf_files']}")
    print(f"TXT Files: {stats['txt_files']}")
    print(f"Total Documents: {stats['total_documents']}")
    print(f"Total Words: {stats['total_words']}")
    print(f"Total Characters: {stats['total_characters']}")
    print(f"Total Size: {format_size(stats['total_size_bytes'])}")


def main() -> None:
    """Run the dataset check and print statistics."""
    raw_dir = Path(__file__).resolve().parents[1] / "data" / "raw"
    if not raw_dir.exists():
        logger.error("Raw dataset directory not found: %s", raw_dir)
        raise SystemExit(1)

    stats = collect_file_statistics(raw_dir)
    print_report(stats)


if __name__ == "__main__":
    main()
