"""
Word-based chunker for MutualFund-LLM.

Input:
    data/cleaned/*.txt

Output:
    data/chunks/chunks.jsonl
    data/chunks/chunks.txt
"""

import json
import logging
import re
from pathlib import Path
from typing import Dict, List


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)


class WordChunker:
    def __init__(self, chunk_size: int = 400, overlap: int = 80):
        if overlap >= chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")

        self.chunk_size = chunk_size
        self.overlap = overlap

    def tokenize_words(self, text: str) -> List[str]:
        return re.findall(r"\S+", text)

    def chunk_text(self, text: str, metadata: Dict) -> List[Dict]:
        words = self.tokenize_words(text)

        chunks = []
        start = 0
        chunk_id = 0
        step = self.chunk_size - self.overlap

        while start < len(words):
            end = min(start + self.chunk_size, len(words))
            chunk_words = words[start:end]

            if len(chunk_words) < 50:
                break

            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "text": " ".join(chunk_words),
                    "metadata": {
                        **metadata,
                        "start_word": start,
                        "end_word": end,
                        "word_count": len(chunk_words),
                    },
                }
            )

            chunk_id += 1
            start += step

        return chunks

    def process_directory(self, input_dir: str, output_dir: str) -> List[Dict]:
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        all_chunks = []

        for file_path in sorted(input_path.glob("*.txt")):
            text = file_path.read_text(encoding="utf-8")

            metadata = {
                "source_file": file_path.name,
                "source_path": str(file_path),
            }

            chunks = self.chunk_text(text, metadata)
            all_chunks.extend(chunks)

            logger.info("Created %s chunks from %s", len(chunks), file_path.name)

        jsonl_path = output_path / "chunks.jsonl"
        txt_path = output_path / "chunks.txt"

        with jsonl_path.open("w", encoding="utf-8") as f:
            for chunk in all_chunks:
                f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

        with txt_path.open("w", encoding="utf-8") as f:
            for chunk in all_chunks:
                f.write(chunk["text"] + "\n\n")

        return all_chunks


def main() -> None:
    chunker = WordChunker(chunk_size=400, overlap=80)

    chunks = chunker.process_directory(
        input_dir="data/cleaned",
        output_dir="data/chunks",
    )

    print("\nChunking Summary")
    print("----------------")
    print(f"Total chunks: {len(chunks)}")
    print("Saved: data/chunks/chunks.jsonl")
    print("Saved: data/chunks/chunks.txt")


if __name__ == "__main__":
    main()