"""
Create dataset folder structure for MutualFund-LLM.

This module creates the required data directories and starter placeholder files
for the dataset collection and preparation pipeline.
"""

import logging
import os
from pathlib import Path
from typing import List


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


DATA_DIRECTORIES = [
    "data/raw/pdfs",
    "data/raw/html",
    "data/cleaned",
    "data/chunks",
    "data/processed",
]
PLACEHOLDER_FILES = [
    ("data/raw/pdfs", ".gitkeep"),
    ("data/raw/html", ".gitkeep"),
    ("data/cleaned", ".gitkeep"),
    ("data/chunks", ".gitkeep"),
    ("data/processed", ".gitkeep"),
]


def create_directories(root_path: Path, directories: List[str]) -> None:
    """Create all required dataset directories."""
    for directory in directories:
        path = root_path / directory
        path.mkdir(parents=True, exist_ok=True)
        logger.info("Created or verified directory: %s", path)


def create_placeholder_files(root_path: Path, placeholders: List[tuple]) -> None:
    """Create starter placeholder files in each dataset directory."""
    for directory, filename in placeholders:
        path = root_path / directory / filename
        if not path.exists():
            path.touch()
            logger.info("Created placeholder file: %s", path)


def build_tree_summary(root_path: Path, base_dir: str = "data") -> str:
    """Return a simple directory tree summary for the created dataset folders."""
    summary_lines = [base_dir + "/"]
    base_path = root_path / base_dir
    for root, dirs, files in os.walk(base_path):
        level = root.replace(str(base_path), "").count(os.sep)
        indent = "    " * (level + 1)
        folder_name = os.path.basename(root)
        if folder_name:
            summary_lines.append(f"{indent}{folder_name}/")
        for file_name in sorted(files):
            summary_lines.append(f"{indent}    {file_name}")
    return "\n".join(summary_lines)


def main() -> None:
    """Run the dataset structure creation script."""
    repo_root = Path(__file__).resolve().parents[1]
    logger.info("Creating dataset structure in %s", repo_root)

    create_directories(repo_root, DATA_DIRECTORIES)
    create_placeholder_files(repo_root, PLACEHOLDER_FILES)

    print("Dataset structure created successfully.")
    print("Folder tree summary:")
    print(build_tree_summary(repo_root, base_dir="data"))


if __name__ == "__main__":
    main()
