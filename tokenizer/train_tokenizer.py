
import logging
from pathlib import Path
from typing import List

from tokenizers import Tokenizer
from tokenizers.implementations import ByteLevelBPETokenizer


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)


DATA_DIR = Path("data/final_corpus")
OUTPUT_DIR = Path("tokenizer")
TOKENIZER_PATH = OUTPUT_DIR / "mutualfund_tokenizer.json"

VOCAB_SIZE = 8000
MIN_FREQUENCY = 2

SPECIAL_TOKENS = [
    "<pad>",
    "<unk>",
    "<bos>",
    "<eos>",
]


def get_training_files(data_dir: Path) -> List[str]:
    """Return all cleaned .txt files for tokenizer training."""
    files = sorted(data_dir.glob("*.txt"))

    if not files:
        raise FileNotFoundError(f"No .txt files found in {data_dir}")

    logger.info("Found %s training files", len(files))
    return [str(file) for file in files]


def train_tokenizer() -> None:
    """Train and save ByteLevel BPE tokenizer."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    files = get_training_files(DATA_DIR)

    tokenizer = ByteLevelBPETokenizer()

    tokenizer.train(
        files=files,
        vocab_size=VOCAB_SIZE,
        min_frequency=MIN_FREQUENCY,
        special_tokens=SPECIAL_TOKENS,
    )

    tokenizer.save(str(TOKENIZER_PATH))

    logger.info("Tokenizer saved to %s", TOKENIZER_PATH)

    print("\nTokenizer Training Summary")
    print("--------------------------")
    print(f"Training files: {len(files)}")
    print(f"Vocab size target: {VOCAB_SIZE}")
    print(f"Saved to: {TOKENIZER_PATH}")


def test_tokenizer() -> None:
    """Quick tokenizer test."""
    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))

    sample = "What is SIP and NAV in mutual funds?"
    encoded = tokenizer.encode(sample)

    print("\nTokenizer Test")
    print("--------------")
    print("Sample:", sample)
    print("Tokens:", encoded.tokens)
    print("Token IDs:", encoded.ids)
    print("Decoded:", tokenizer.decode(encoded.ids))


def main() -> None:
    train_tokenizer()
    test_tokenizer()


if __name__ == "__main__":
    main()