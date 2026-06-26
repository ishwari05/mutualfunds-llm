"""
Dataset Cleaning Pipeline for MutualFund-LLM.
Processes raw crawled HTML text to produce a high-quality, deduplicated educational dataset.
"""

import logging
import os
import re
import shutil
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set, Tuple

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

RAW_DIR = Path("data/raw/html")
CLEANED_DIR = Path("data/cleaned")

PRIORITY_KEYWORDS = [
    "mutual fund basics",
    "sip",
    "nav",
    "elss",
    "kyc",
    "expense ratio",
    "exit load",
    "risk",
    "asset allocation",
    "diversification",
    "equity fund",
    "debt fund",
    "hybrid fund",
    "etf",
    "index fund",
    "investor education",
    "portfolio management",
    "financial planning",
    "compounding",
    "rupee cost averaging",
    "goal-based investing"
]

CALCULATOR_KEYWORDS = [
    "calculator",
    "emi",
    "wealth calculator",
    "retirement calculator",
    "sip calculator",
    "swp calculator"
]

BOILERPLATE_REGEX = re.compile(
    r"(copyright|all rights reserved|terms and conditions|privacy policy|contact us|"
    r"login|sign up|sign in|register|forgot password|cookie notice|share on|tweet)",
    re.IGNORECASE
)

def get_bigrams(words: List[str]) -> Set[Tuple[str, str]]:
    if len(words) < 2:
        return set()
    return set(zip(words[:-1], words[1:]))

def jaccard_similarity(set1: Set, set2: Set) -> float:
    intersection = len(set1.intersection(set2))
    union = len(set1.union(set2))
    if union == 0:
        return 0.0
    return intersection / union

def clean_lines(text: str) -> str:
    """Remove boilerplate lines from text."""
    lines = text.split("\n")
    cleaned_lines = []
    for line in lines:
        if len(line.strip()) == 0:
            continue
        if BOILERPLATE_REGEX.search(line):
            continue
        cleaned_lines.append(line.strip())
    
    # Re-join and compress spaces
    cleaned_text = "\n".join(cleaned_lines)
    cleaned_text = re.sub(r'[ \t]+', ' ', cleaned_text)
    return cleaned_text

def is_calculator_or_table(text: str, lower_text: str) -> bool:
    """Check if the text is heavily tabular or calculator focused."""
    # Check digit density
    digit_count = sum(c.isdigit() for c in text)
    if len(text) > 0 and (digit_count / len(text)) > 0.15:
        return True
        
    # Check calculator keywords
    if any(kw in lower_text for kw in CALCULATOR_KEYWORDS):
        return True
        
    return False

def analyze_document(text: str) -> Dict:
    """Compute statistics and quality score for a document."""
    words = text.split()
    word_count = len(words)
    paragraphs = [p for p in text.split('\n') if p.strip()]
    paragraph_count = len(paragraphs)
    
    lower_text = text.lower()
    keyword_count = sum(lower_text.count(kw) for kw in PRIORITY_KEYWORDS)
    
    score = (word_count * 0.05) + (keyword_count * 5.0) + (paragraph_count * 1.5)
    
    return {
        "word_count": word_count,
        "paragraph_count": paragraph_count,
        "keyword_count": keyword_count,
        "score": score,
        "words": words
    }

def main():
    if CLEANED_DIR.exists():
        shutil.rmtree(CLEANED_DIR)
    CLEANED_DIR.mkdir(parents=True, exist_ok=True)
    
    raw_files = list(RAW_DIR.glob("*.txt"))
    logger.info(f"Found {len(raw_files)} raw files.")
    
    saved_docs = []
    removed_count = 0
    total_words = 0
    total_chars = 0
    
    # Store bigrams of saved documents for deduplication
    saved_bigrams: List[Set[Tuple[str, str]]] = []
    
    for file_path in raw_files:
        try:
            text = file_path.read_text(encoding="utf-8")
        except Exception as e:
            logger.warning(f"Failed to read {file_path.name}: {e}")
            removed_count += 1
            continue
            
        # 1. Clean Boilerplate
        cleaned_text = clean_lines(text)
        lower_cleaned = cleaned_text.lower()
        
        # 2. Check Calculators / Factsheets
        if is_calculator_or_table(cleaned_text, lower_cleaned):
            removed_count += 1
            continue
            
        # 3. Analyze Document
        stats = analyze_document(cleaned_text)
        
        word_count = stats["word_count"]
        score = stats["score"]
        keyword_count = stats["keyword_count"]
        words = stats["words"]
        
        # 4. Quality Filters
        if word_count < 200:
            removed_count += 1
            continue
            
        if score < 60:
            removed_count += 1
            continue
            
        # Educational content ratio: at least 2 keywords per 200 words
        if keyword_count < (word_count / 100):
            removed_count += 1
            continue
            
        # 5. Deduplication
        doc_bigrams = get_bigrams(words)
        is_duplicate = False
        for saved_bigram_set in saved_bigrams:
            sim = jaccard_similarity(doc_bigrams, saved_bigram_set)
            if sim > 0.85:
                is_duplicate = True
                break
                
        if is_duplicate:
            removed_count += 1
            continue
            
        # Passed all checks, save document
        saved_bigrams.append(doc_bigrams)
        saved_docs.append({
            "name": file_path.name,
            "text": cleaned_text,
            "word_count": word_count,
            "char_count": len(cleaned_text),
            "score": score
        })
        
        # Write to cleaned dir
        output_path = CLEANED_DIR / file_path.name
        output_path.write_text(cleaned_text, encoding="utf-8")
        
        total_words += word_count
        total_chars += len(cleaned_text)
    
    # Generate Report
    cleaned_count = len(saved_docs)
    avg_words = total_words / cleaned_count if cleaned_count > 0 else 0
    
    top_largest = sorted(saved_docs, key=lambda x: x["word_count"], reverse=True)[:20]
    top_quality = sorted(saved_docs, key=lambda x: x["score"], reverse=True)[:20]
    
    print("\n" + "="*50)
    print("## Dataset Cleaning Summary")
    print("="*50)
    print(f"Raw Files: {len(raw_files)}")
    print(f"Cleaned Files: {cleaned_count}")
    print(f"Removed Files: {removed_count}")
    print(f"Total Words: {total_words}")
    print(f"Total Characters: {total_chars}")
    print(f"Average Words Per File: {avg_words:.0f}")
    
    print("\nTop 20 Largest Documents:")
    for idx, doc in enumerate(top_largest, 1):
        print(f"{idx}. {doc['name']} ({doc['word_count']} words)")
        
    print("\nTop 20 Highest Quality Documents:")
    for idx, doc in enumerate(top_quality, 1):
        print(f"{idx}. {doc['name']} (Score: {doc['score']:.2f})")
        
    print("="*50)

if __name__ == "__main__":
    main()
