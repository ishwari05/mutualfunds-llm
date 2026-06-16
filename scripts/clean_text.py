"""
Text cleaning pipeline for MutualFund-LLM.

This module cleans extracted HTML and PDF text, normalizes whitespace, removes
URLs and page numbers, condenses punctuation, and writes clean output into
`data/cleaned/`.
"""

import logging
import re
from pathlib import Path
from typing import Dict, List, Tuple


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


SOURCE_DIRECTORIES = ["data/raw/html", "data/processed"]
OUTPUT_DIRECTORY = "data/cleaned"

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
PAGE_NUMBER_PATTERN = re.compile(r"^\s*(page|pg|p)\.?\s*\d+\s*$", flags=re.IGNORECASE)
PAGE_DIGIT_LINE_PATTERN = re.compile(r"^\s*\d+\s*$")
EXCESSIVE_PUNCTUATION_PATTERN = re.compile(r"([!?.:;,\-]){2,}")
MULTI_SPACE_PATTERN = re.compile(r"[ \t]+")


def normalize_text(text: str) -> str:
    """Normalize raw text for downstream tokenizer training."""
    text = text.lower()
    text = URL_PATTERN.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    lines: List[str] = []
    seen_lines: set[str] = set()

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if PAGE_NUMBER_PATTERN.match(line) or PAGE_DIGIT_LINE_PATTERN.match(line):
            continue

        line = MULTI_SPACE_PATTERN.sub(" ", line)
        line = EXCESSIVE_PUNCTUATION_PATTERN.sub(lambda match: match.group(1) * 2, line)
        line = re.sub(r"\s*\n\s*", "\n", line)

        if line in seen_lines:
            continue

        seen_lines.add(line)
        lines.append(line)

    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{2,}", "\n\n", cleaned)
    return cleaned.strip()


def clean_file(input_path: Path, output_path: Path) -> Tuple[int, int]:
    """Clean a single file and return word/character counts."""
    try:
        text = input_path.read_text(encoding="utf-8", errors="ignore")
    except OSError as error:
        logger.error("Unable to read %s: %s", input_path, error)
        raise

    cleaned_text = normalize_text(text)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(cleaned_text, encoding="utf-8")
    logger.info("Cleaned file written to %s", output_path)

    return len(cleaned_text.split()), len(cleaned_text)


def collect_source_files(source_dirs: List[str]) -> List[Path]:
    """Collect all text source files from source directories."""
    files: List[Path] = []
    for source_dir in source_dirs:
        root = Path(source_dir)
        if not root.exists():
            logger.warning("Skipping missing source directory: %s", root)
            continue
        files.extend(sorted(root.rglob("*.txt")))
    return files


def summarize_cleaning(stats: Dict[str, int]) -> None:
    """Print summary statistics after cleaning."""
    print("Cleaning Summary")
    print("----------------")
    print(f"Source files processed: {stats['files_processed']}")
    print(f"Total words written: {stats['total_words']}")
    print(f"Total characters written: {stats['total_characters']}")
    print(f"Target directory: {OUTPUT_DIRECTORY}")


def main() -> None:
    """Run the cleaning pipeline across raw HTML and processed PDF sources."""
    repo_root = Path(__file__).resolve().parents[1]
    output_root = repo_root / OUTPUT_DIRECTORY
    output_root.mkdir(parents=True, exist_ok=True)

    source_paths = [str(repo_root / path) for path in SOURCE_DIRECTORIES]
    source_files = collect_source_files(source_paths)

    if not source_files:
        logger.warning("No source files found to clean")
        return

    stats = {
        "files_processed": 0,
        "total_words": 0,
        "total_characters": 0,
    }

    for source_file in source_files:
        relative_name = source_file.stem
        output_path = output_root / f"{relative_name}.txt"
        try:
            words, characters = clean_file(source_file, output_path)
            stats["files_processed"] += 1
            stats["total_words"] += words
            stats["total_characters"] += characters
        except Exception:
            logger.exception("Failed to clean file: %s", source_file)

    summarize_cleaning(stats)


if __name__ == "__main__":
    main()
