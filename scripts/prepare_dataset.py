import logging
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)


DATA_DIR = Path("data/final_corpus")
TOKENIZER_PATH = Path("tokenizer/mutualfund_tokenizer.json")
OUTPUT_DIR = Path("data/processed")

TRAIN_PATH = OUTPUT_DIR / "train.bin"
VAL_PATH = OUTPUT_DIR / "val.bin"

TRAIN_SPLIT = 0.9


def load_corpus() -> str:
    """Load all cleaned text files into one corpus."""
    files = sorted(DATA_DIR.glob("*.txt"))

    if not files:
        raise FileNotFoundError("No cleaned text files found in data/cleaned")

    texts = []

    for file_path in files:
        text = file_path.read_text(encoding="utf-8").strip()
        if text:
            texts.append(text)

    corpus = "\n\n".join(texts)

    logger.info("Loaded %s files", len(files))
    logger.info("Corpus characters: %s", len(corpus))
    logger.info("Corpus words: %s", len(corpus.split()))

    return corpus


def encode_corpus(corpus: str) -> list[int]:
    """Encode corpus using trained tokenizer."""
    if not TOKENIZER_PATH.exists():
        raise FileNotFoundError("Tokenizer not found. Run tokenizer/train_tokenizer.py first.")

    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
    encoded = tokenizer.encode(corpus)

    token_ids = encoded.ids

    logger.info("Total tokens: %s", len(token_ids))
    logger.info("Unique tokens used: %s", len(set(token_ids)))

    return token_ids


def save_dataset(token_ids: list[int]) -> None:
    """Save train and validation token IDs as binary files."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    data = np.array(token_ids, dtype=np.uint16)

    split_idx = int(len(data) * TRAIN_SPLIT)

    train_data = data[:split_idx]
    val_data = data[split_idx:]

    train_data.tofile(TRAIN_PATH)
    val_data.tofile(VAL_PATH)

    print("\nDataset Preparation Summary")
    print("---------------------------")
    print(f"Total tokens: {len(data)}")
    print(f"Train tokens: {len(train_data)}")
    print(f"Val tokens: {len(val_data)}")
    print(f"Train saved to: {TRAIN_PATH}")
    print(f"Val saved to: {VAL_PATH}")


def main() -> None:
    corpus = load_corpus()
    token_ids = encode_corpus(corpus)
    save_dataset(token_ids)


if __name__ == "__main__":
    main()