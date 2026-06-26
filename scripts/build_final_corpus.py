import json
import logging
import os
import re
import shutil
from collections import Counter
from hashlib import sha256
from pathlib import Path
from typing import Dict, List, Set, Any

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except ImportError:
    print("Please install scikit-learn: pip install scikit-learn")
    exit(1)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# The specific categorical directories to pull from
SOURCE_DIRS = [
    "data/cleaned",
    "data/mutual_funds",
    "data/investing_basics",
    "data/bonds",
    "data/etfs",
    "data/taxation",
    "data/portfolio_management",
    "data/risk_management",
    "data/retirement",
    "data/glossary",
    "data/faq"
]

OUTPUT_DIR = Path("data/final_corpus")
REPORT_PATH = Path("data/reports/final_dataset_report.json")

def read_metadata(text: str) -> Dict[str, Any]:
    """Parse header metadata from file, return text content separately."""
    metadata = {}
    content = text
    if text.startswith("--- METADATA ---"):
        parts = text.split("----------------\n\n", 1)
        if len(parts) == 2:
            header, content = parts
            for line in header.split("\n"):
                if ": " in line:
                    key, val = line.split(": ", 1)
                    metadata[key.strip()] = val.strip()
    return metadata, content.strip()

def normalize_filename(name: str) -> str:
    name = name.lower()
    name = re.sub(r"[^a-z0-9]+", "_", name)
    return name.strip("_") + ".txt"

def build_corpus():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    Path("data/reports").mkdir(parents=True, exist_ok=True)

    logger.info("Scanning source directories for high-quality files...")
    
    all_files = []
    for d in SOURCE_DIRS:
        p = Path(d)
        if p.exists() and p.is_dir():
            all_files.extend(list(p.glob("*.txt")))
            
    logger.info(f"Found {len(all_files)} potential source files.")

    # Tracking
    valid_docs = []
    seen_hashes = set()
    removed_count = 0
    suspicious_docs = []

    # 1. Exact Deduplication and Noisy filtering
    for f in all_files:
        try:
            text = f.read_text(encoding="utf-8")
        except Exception:
            continue

        metadata, content = read_metadata(text)
        if not content:
            continue

        words = content.split()
        word_count = len(words)
        
        doc_hash = sha256(content.encode('utf-8')).hexdigest()
        if doc_hash in seen_hashes:
            removed_count += 1
            continue
            
        seen_hashes.add(doc_hash)

        # Advanced filtering
        # Drop paragraphs that are known disclaimers or table data
        clean_paragraphs = []
        BAD_KEYWORDS = [
            "calculator", "past performance", "nav history", "legal disclaimer", 
            "scheme details", "mutual fund listings", "click here", "toll free", 
            "customer care", "all rights reserved", "terms and conditions",
            "statutory details", "past performance may or may not be sustained"
        ]
        
        for p in content.split("\n\n"):
            p_lower = p.lower()
            if len(p.split()) < 10:
                continue # Skip tiny lines
            if any(bad in p_lower for bad in BAD_KEYWORDS):
                continue
            clean_paragraphs.append(p)
            
        content = "\n\n".join(clean_paragraphs)
        if not content:
            removed_count += 1
            suspicious_docs.append({"file": f.name, "word_count": word_count, "reason": "All content filtered out"})
            continue

        words = content.split()
        word_count = len(words)

        # Noise check (tables, stock prices, calculators)
        digit_count = sum(c.isdigit() for c in content)
        alpha_count = sum(c.isalpha() for c in content)
        total_chars = len(content)
        
        is_suspicious = False
        if total_chars > 0:
            if (digit_count / total_chars) > 0.15: # Stricter digit ratio
                is_suspicious = True
            elif (alpha_count / total_chars) < 0.70: # Stricter alpha ratio
                is_suspicious = True
                
        if is_suspicious or word_count < 150: # Stricter length limit
            removed_count += 1
            suspicious_docs.append({
                "file": f.name,
                "word_count": word_count,
                "reason": "Suspicious digit/alpha ratio or too short"
            })
            continue

        valid_docs.append({
            "original_path": f,
            "filename": normalize_filename(f.name),
            "content": content,
            "metadata": metadata,
            "word_count": word_count,
            "category": f.parent.name
        })

    logger.info(f"Valid docs after exact dedup and noise filter: {len(valid_docs)}")

    # 2. Near-Deduplication (Cosine Similarity)
    if valid_docs:
        texts = [doc['content'] for doc in valid_docs]
        vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
        tfidf_matrix = vectorizer.fit_transform(texts)
        cosine_sim = cosine_similarity(tfidf_matrix)

        keep_indices = set(range(len(valid_docs)))
        SIMILARITY_THRESHOLD = 0.92

        for i in range(len(valid_docs)):
            if i not in keep_indices: continue
            for j in range(i + 1, len(valid_docs)):
                if j not in keep_indices: continue
                if cosine_sim[i, j] > SIMILARITY_THRESHOLD:
                    # remove the shorter one
                    if valid_docs[i]['word_count'] >= valid_docs[j]['word_count']:
                        keep_indices.remove(j)
                    else:
                        keep_indices.remove(i)
                        break

        final_docs = [valid_docs[i] for i in sorted(list(keep_indices))]
        removed_count += (len(valid_docs) - len(final_docs))
    else:
        final_docs = []

    # 3. Write to Final Corpus
    total_words = 0
    categories = Counter()
    
    # Sort docs by length to track largest
    final_docs.sort(key=lambda x: x['word_count'], reverse=True)

    for doc in final_docs:
        out_path = OUTPUT_DIR / doc['filename']
        # To avoid name collisions, ensure uniqueness
        counter = 1
        while out_path.exists():
            base = doc['filename'].replace(".txt", "")
            out_path = OUTPUT_DIR / f"{base}_{counter}.txt"
            counter += 1

        total_words += doc['word_count']
        categories[doc['category']] += 1
        
        # Write clean content
        out_path.write_text(doc['content'], encoding="utf-8")

    # Generate Report
    avg_words = total_words / len(final_docs) if final_docs else 0
    estimated_tokens = int(total_words * 1.3)
    
    top_20_largest = [{"file": d['filename'], "words": d['word_count']} for d in final_docs[:20]]
    
    # Sort suspicious by word count descending
    suspicious_docs.sort(key=lambda x: x['word_count'], reverse=True)
    top_20_suspicious = suspicious_docs[:20]

    report = {
        "Total Files": len(final_docs),
        "Total Words": total_words,
        "Estimated Tokens": estimated_tokens,
        "Average Words Per Document": round(avg_words, 2),
        "Documents Per Category": dict(categories),
        "Removed Files Count": removed_count,
        "Top 20 Largest Documents": top_20_largest,
        "Top 20 Suspicious/Noisy Documents": top_20_suspicious
    }

    with REPORT_PATH.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    # Print Report
    print("\n" + "="*50)
    print("FINAL CORPUS DATASET REPORT")
    print("="*50)
    print(f"Total Files in Final Corpus: {report['Total Files']}")
    print(f"Total Words: {report['Total Words']:,}")
    print(f"Estimated Tokens: {report['Estimated Tokens']:,}")
    print(f"Average Words Per Document: {report['Average Words Per Document']}")
    print(f"Removed Files Count: {report['Removed Files Count']}")
    
    print("\nDocuments Per Category:")
    for cat, count in report['Documents Per Category'].items():
        print(f"  - {cat}: {count}")
        
    print("\nTop 5 Largest Documents:")
    for doc in top_20_largest[:5]:
        print(f"  - {doc['file']} ({doc['words']:,} words)")
        
    print(f"\nReport saved to: {REPORT_PATH}")
    print("="*50 + "\n")

if __name__ == "__main__":
    build_corpus()
