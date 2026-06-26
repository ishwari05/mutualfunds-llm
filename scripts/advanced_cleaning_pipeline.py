import json
import logging
import math
import os
import re
import unicodedata
from collections import Counter
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from typing import Any, Dict, List, Tuple
from urllib.parse import urlparse

try:
    from tqdm import tqdm
except ImportError:
    print("Please install tqdm: pip install tqdm")
    exit(1)

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except ImportError:
    print("Please install scikit-learn: pip install scikit-learn")
    exit(1)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Categories and their keywords for classification
CATEGORIES = {
    "mutual_funds": ["mutual fund", "nav", "amc", "aum", "scheme", "fund manager"],
    "investing_basics": ["investing", "compound interest", "inflation", "personal finance", "savings"],
    "bonds": ["bond", "debt fund", "yield", "duration", "credit risk", "interest rate"],
    "etfs": ["etf", "exchange traded fund", "index fund", "tracking error"],
    "taxation": ["tax", "elss", "section 80c", "capital gains", "stcg", "ltcg"],
    "portfolio_management": ["asset allocation", "rebalancing", "diversification", "portfolio"],
    "risk_management": ["risk", "volatility", "drawdown", "standard deviation", "beta"],
    "retirement": ["retirement", "pension", "annuity", "fire", "post-retirement"],
    "glossary": ["meaning", "definition", "what is", "glossary", "terms"],
    "faq": ["faq", "frequently asked questions", "question", "answer"]
}

# Core finance keywords to ensure the document is educational finance content
FINANCE_KEYWORDS = [
    "mutual fund", "sip", "nav", "elss", "etf", "equity", "debt fund", "bond",
    "asset allocation", "diversification", "inflation", "risk", "portfolio",
    "financial planning", "retirement", "tax", "compounding", "interest", "index"
]

class DataCleaner:
    def __init__(self):
        self.html_pattern = re.compile(r"<[^>]+>")
        self.css_js_pattern = re.compile(r"\{(.*?)\}", re.DOTALL)
        self.boilerplate_keywords = [
            "cookie policy", "privacy policy", "terms of service", "terms and conditions",
            "all rights reserved", "copyright", "subscribe to our newsletter", "sign up",
            "login", "forgot password", "share on facebook", "share on twitter", "read more"
        ]

    def clean_text(self, text: str) -> str:
        if not text:
            return ""
        text = self.html_pattern.sub(" ", text)
        text = self.css_js_pattern.sub(" ", text)
        text = unicodedata.normalize("NFKC", text)
        text = text.replace('"', '"').replace('"', '"')
        text = text.replace(''', "'").replace(''', "'")
        text = text.replace("–", "-").replace("—", "-")
        
        lines = text.split("\n")
        cleaned_lines = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            line_lower = line.lower()
            if any(bp in line_lower for bp in self.boilerplate_keywords):
                continue
            cleaned_lines.append(line)
            
        text = "\n".join(cleaned_lines)
        text = re.sub(r'[ \t]+', ' ', text)
        return text.strip()

class QualityFilter:
    def __init__(self, min_words: int = 250, min_keywords: int = 3):
        self.min_words = min_words
        self.min_keywords = min_keywords

    def evaluate(self, text: str) -> Tuple[bool, float, Dict[str, Any]]:
        words = text.split()
        word_count = len(words)
        
        if word_count < self.min_words:
            return False, 0.0, {"word_count": word_count, "reason": f"Too short (<{self.min_words} words)"}
            
        text_lower = text.lower()
        keyword_hits = sum(1 for kw in FINANCE_KEYWORDS if kw in text_lower)
        
        if keyword_hits < self.min_keywords:
            return False, 0.0, {"word_count": word_count, "reason": f"Low keyword count (<{self.min_keywords})"}
            
        # Check if mostly tables/numbers
        alpha_count = sum(c.isalpha() for c in text)
        digit_count = sum(c.isdigit() for c in text)
        total_chars = len(text)
        
        if total_chars > 0:
            if (digit_count / total_chars) > 0.25:
                return False, 0.0, {"word_count": word_count, "reason": "Too many numbers (likely table/data)"}
            if (alpha_count / total_chars) < 0.6:
                return False, 0.0, {"word_count": word_count, "reason": "Too few alphabet characters (likely table/data)"}
        
        # Calculate a quality score between 0 and 1
        vocab_diversity = len(set(w.lower() for w in words)) / word_count
        score = min(1.0, (vocab_diversity * 0.5) + (keyword_hits * 0.05))
        
        stats = {
            "word_count": word_count,
            "keyword_hits": keyword_hits,
            "vocab_diversity": round(vocab_diversity, 3),
            "quality_score": round(score, 3)
        }
        
        return True, score, stats

class Deduplicator:
    def __init__(self, similarity_threshold: float = 0.90):
        self.similarity_threshold = similarity_threshold
        self.seen_hashes = set()

    def is_exact_duplicate(self, text: str) -> bool:
        doc_hash = sha256(text.encode('utf-8')).hexdigest()
        if doc_hash in self.seen_hashes:
            return True
        self.seen_hashes.add(doc_hash)
        return False

    def find_near_duplicates(self, documents: List[Dict]) -> List[int]:
        if not documents:
            return []
        texts = [doc['content'] for doc in documents]
        vectorizer = TfidfVectorizer(max_features=10000, stop_words='english')
        tfidf_matrix = vectorizer.fit_transform(texts)
        cosine_sim = cosine_similarity(tfidf_matrix)
        
        keep_indices = set(range(len(documents)))
        for i in range(len(documents)):
            if i not in keep_indices: continue
            for j in range(i + 1, len(documents)):
                if j not in keep_indices: continue
                if cosine_sim[i, j] > self.similarity_threshold:
                    if documents[i].get('quality_score', 0) >= documents[j].get('quality_score', 0):
                        keep_indices.remove(j)
                    else:
                        keep_indices.remove(i)
                        break
        return sorted(list(keep_indices))

def classify_topic(text: str) -> str:
    text_lower = text.lower()
    scores = {category: 0 for category in CATEGORIES}
    
    for category, keywords in CATEGORIES.items():
        for kw in keywords:
            scores[category] += text_lower.count(kw)
            
    best_category = max(scores, key=scores.get)
    if scores[best_category] == 0:
        return "investing_basics"  # Default fallback
    return best_category

def slugify(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_")

class Pipeline:
    def __init__(self, input_dir: str, output_dir: str):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.cleaner = DataCleaner()
        self.filter = QualityFilter()
        self.deduplicator = Deduplicator()
        
        self.reports_dir = self.output_dir / "reports"
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        
        self.stats = {
            "total_raw": 0,
            "exact_dupes_removed": 0,
            "near_dupes_removed": 0,
            "quality_filtered": 0,
            "total_cleaned": 0,
            "total_words_final": 0,
            "domains": Counter()
        }

    def run(self):
        logger.info(f"Starting pipeline. Reading from {self.input_dir}")
        raw_files = list(self.input_dir.glob("*.json"))
        
        valid_docs = []
        quality_failures = []
        
        for file_path in tqdm(raw_files, desc="Cleaning & Filtering"):
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    doc = json.load(f)
            except Exception as e:
                logger.error(f"Failed to read {file_path}: {e}")
                continue
                
            self.stats["total_raw"] += 1
            raw_content = doc.get("content", "")
            cleaned_content = self.cleaner.clean_text(raw_content)
            
            if self.deduplicator.is_exact_duplicate(cleaned_content):
                self.stats["exact_dupes_removed"] += 1
                continue
                
            is_valid, score, filter_stats = self.filter.evaluate(cleaned_content)
            
            if not is_valid:
                self.stats["quality_filtered"] += 1
                continue
                
            parsed_url = urlparse(doc.get("url", ""))
            domain = parsed_url.netloc if parsed_url.netloc else "unknown"
            
            processed_doc = {
                "url": doc.get("url", ""),
                "title": doc.get("title", ""),
                "content": cleaned_content,
                "word_count": filter_stats["word_count"],
                "quality_score": score,
                "source_domain": domain,
                "topic": classify_topic(cleaned_content)
            }
            valid_docs.append(processed_doc)
            
        logger.info(f"Near-duplicate detection on {len(valid_docs)} documents...")
        keep_indices = self.deduplicator.find_near_duplicates(valid_docs)
        self.stats["near_dupes_removed"] = len(valid_docs) - len(keep_indices)
        final_docs = [valid_docs[i] for i in keep_indices]
        
        # Save Outputs
        logger.info("Saving categorized outputs...")
        for doc in final_docs:
            self.stats["total_words_final"] += doc['word_count']
            self.stats["domains"][doc['source_domain']] += 1
            self.stats["total_cleaned"] += 1
            
            topic_dir = self.output_dir / doc['topic']
            topic_dir.mkdir(parents=True, exist_ok=True)
            
            domain_clean = slugify(doc['source_domain'])
            title_clean = slugify(doc['title'])[:50]
            if not title_clean:
                title_clean = slugify(doc['url'])[:50]
                
            filename = f"{domain_clean}_{title_clean}.txt"
            filepath = topic_dir / filename
            
            # Format with Metadata Header
            header = f"--- METADATA ---\n"
            header += f"Source: {doc['url']}\n"
            header += f"Website: {doc['source_domain']}\n"
            header += f"Topic: {doc['topic']}\n"
            header += f"Word Count: {doc['word_count']}\n"
            header += f"Quality Score: {doc['quality_score']}\n"
            header += f"----------------\n\n"
            
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(header + doc['content'])
                
        with open(self.reports_dir / "cleaning_report.json", 'w') as f:
            json.dump(self.stats, f, indent=4)
            
        logger.info("Pipeline completed successfully!")
        print(f"\nFinal Statistics:")
        print(f"Total Raw: {self.stats['total_raw']}")
        print(f"Cleaned Retained: {self.stats['total_cleaned']}")
        print(f"Total Tokens Estimate: {int(self.stats['total_words_final'] * 1.3):,}")

if __name__ == "__main__":
    os.makedirs("data/raw/json", exist_ok=True)
    pipeline = Pipeline(
        input_dir="data/raw/json",
        output_dir="data"
    )
    pipeline.run()
