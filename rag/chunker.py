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
        # Split into paragraphs
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        
        chunks = []
        current_chunk_words = []
        current_chunk_text = ""
        chunk_id = 0
        
        for p in paragraphs:
            # Split paragraph into sentences roughly using punctuation
            sentences = re.split(r'(?<=[.!?])\s+', p)
            sentences = [s.strip() for s in sentences if s.strip()]
            
            for sentence in sentences:
                sentence_words = sentence.split()
                if not sentence_words:
                    continue
                    
                # If adding this sentence exceeds chunk size, save current chunk and overlap
                if len(current_chunk_words) + len(sentence_words) > self.chunk_size and current_chunk_words:
                    chunks.append({
                        "chunk_id": chunk_id,
                        "text": current_chunk_text.strip(),
                        "metadata": {
                            **metadata,
                            "word_count": len(current_chunk_words),
                        }
                    })
                    chunk_id += 1
                    
                    # Create overlap by keeping the last few sentences
                    overlap_words = []
                    overlap_text = ""
                    # We can iterate sentences in the current chunk backwards
                    # We need to store sentences for the current chunk.
                    # Let's split current_chunk_text into sentences
                    prev_sentences = re.split(r'(?<=[.!?])\s+', current_chunk_text.strip())
                    prev_sentences = [s.strip() for s in prev_sentences if s.strip()]
                    
                    for s in reversed(prev_sentences):
                        s_words = s.split()
                        if len(overlap_words) + len(s_words) > self.overlap:
                            break
                        # Insert at beginning since we are iterating backwards
                        overlap_words = s_words + overlap_words
                        overlap_text = s + " " + overlap_text
                    
                    current_chunk_words = overlap_words + sentence_words
                    current_chunk_text = overlap_text + sentence + " "
                else:
                    current_chunk_words.extend(sentence_words)
                    current_chunk_text += sentence + " "
                    
            # Add paragraph breaks
            current_chunk_text += "\n\n"
            
        # Add the last chunk
        if len(current_chunk_words) >= 30: # Only add if it has meaningful content
            chunks.append({
                "chunk_id": chunk_id,
                "text": current_chunk_text.strip(),
                "metadata": {
                    **metadata,
                    "word_count": len(current_chunk_words),
                }
            })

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
        input_dir="data/final_corpus",
        output_dir="data/chunks",
    )

    print("\nChunking Summary")
    print("----------------")
    print(f"Total chunks: {len(chunks)}")
    print("Saved: data/chunks/chunks.jsonl")
    print("Saved: data/chunks/chunks.txt")


if __name__ == "__main__":
    main()