
import json
import logging
import math
import pickle
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)


class ScratchVectorDB:
    """
    Simple vector database using TF-IDF and cosine similarity.
    """

    def __init__(self) -> None:
        self.chunks: List[Dict] = []
        self.vocab: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}
        self.vectors: List[List[float]] = []

    def tokenize(self, text: str) -> List[str]:
        """Convert text into lowercase word tokens."""
        return re.findall(r"\b[a-zA-Z]{2,}\b", text.lower())

    def fit(self, chunks: List[Dict]) -> None:
        """Build vocabulary, IDF scores, and TF-IDF vectors."""
        self.chunks = chunks

        tokenized_docs = [self.tokenize(chunk["text"]) for chunk in chunks]

        vocab_set = set()
        for tokens in tokenized_docs:
            vocab_set.update(tokens)

        self.vocab = {
            token: idx for idx, token in enumerate(sorted(vocab_set))
        }

        num_docs = len(tokenized_docs)

        for token in self.vocab:
            docs_with_token = sum(
                1 for tokens in tokenized_docs if token in tokens
            )
            self.idf[token] = math.log(
                (num_docs + 1) / (docs_with_token + 1)
            ) + 1

        self.vectors = [self._tfidf_vector(tokens) for tokens in tokenized_docs]

        logger.info("Vector DB fitted successfully")
        logger.info("Chunks: %s", len(self.chunks))
        logger.info("Vocabulary size: %s", len(self.vocab))

    def _tfidf_vector(self, tokens: List[str]) -> List[float]:
        """Create a TF-IDF vector for tokenized text."""
        vector = [0.0] * len(self.vocab)

        if not tokens:
            return vector

        counts = Counter(tokens)
        total_tokens = len(tokens)

        for token, count in counts.items():
            if token in self.vocab:
                idx = self.vocab[token]
                tf = count / total_tokens
                vector[idx] = tf * self.idf[token]

        return vector

    def _cosine_similarity(
        self,
        vector_a: List[float],
        vector_b: List[float],
    ) -> float:
        """Calculate cosine similarity between two vectors."""
        dot_product = sum(a * b for a, b in zip(vector_a, vector_b))
        norm_a = math.sqrt(sum(a * a for a in vector_a))
        norm_b = math.sqrt(sum(b * b for b in vector_b))

        if norm_a == 0 or norm_b == 0:
            return 0.0

        return dot_product / (norm_a * norm_b)

    def search(self, query: str, top_k: int = 5) -> List[Tuple[float, Dict]]:
        """Search top-k most similar chunks for a query."""
        query_tokens = self.tokenize(query)
        query_vector = self._tfidf_vector(query_tokens)

        scores = []

        for chunk, vector in zip(self.chunks, self.vectors):
            score = self._cosine_similarity(query_vector, vector)
            scores.append((score, chunk))

        scores.sort(key=lambda x: x[0], reverse=True)
        return scores[:top_k]

    def save(self, path: str) -> None:
        """
        Save vector DB data to disk.

        Important:
        We save a plain dictionary, not the full class object.
        This avoids pickle module-name errors when running with `python -m`.
        """
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "chunks": self.chunks,
            "vocab": self.vocab,
            "idf": self.idf,
            "vectors": self.vectors,
        }

        with output_path.open("wb") as f:
            pickle.dump(data, f)

        logger.info("Saved vector DB to %s", output_path)

    @staticmethod
    def load(path: str) -> "ScratchVectorDB":
        """
        Load vector DB data from disk.

        Reconstructs ScratchVectorDB from saved dictionary.
        """
        with Path(path).open("rb") as f:
            data = pickle.load(f)

        db = ScratchVectorDB()
        db.chunks = data["chunks"]
        db.vocab = data["vocab"]
        db.idf = data["idf"]
        db.vectors = data["vectors"]

        return db


def load_chunks(chunks_path: str) -> List[Dict]:
    """Load chunks from JSONL file."""
    chunks = []

    with Path(chunks_path).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunks.append(json.loads(line))

    return chunks


def main() -> None:
    chunks_path = "data/chunks/chunks.jsonl"
    output_path = "data/processed/vector_db.pkl"

    chunks = load_chunks(chunks_path)

    if not chunks:
        raise ValueError("No chunks found. Run rag/chunker.py first.")

    db = ScratchVectorDB()
    db.fit(chunks)
    db.save(output_path)

    print("\nVector DB Summary")
    print("-----------------")
    print(f"Total chunks indexed: {len(db.chunks)}")
    print(f"Vocabulary size: {len(db.vocab)}")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()