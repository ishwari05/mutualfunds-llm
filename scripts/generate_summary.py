import os
import json
from pathlib import Path
from collections import defaultdict

def generate_summary(data_dir="data"):
    data_path = Path(data_dir)
    if not data_path.exists():
        print(f"Data directory {data_dir} does not exist.")
        return

    total_docs = 0
    total_words = 0
    category_counts = defaultdict(int)
    total_quality_score = 0.0

    print(f"Scanning '{data_dir}' for dataset text files...")

    # Iterate through topic folders
    for topic_dir in data_path.iterdir():
        if topic_dir.is_dir() and topic_dir.name not in ['raw', 'reports']:
            for txt_file in topic_dir.glob("*.txt"):
                try:
                    with open(txt_file, 'r', encoding='utf-8') as f:
                        lines = f.readlines()
                        
                    # Extract metadata from header
                    word_count = 0
                    quality_score = 0.0
                    for line in lines:
                        if line.startswith("Word Count:"):
                            word_count = int(line.split(":")[1].strip())
                        elif line.startswith("Quality Score:"):
                            quality_score = float(line.split(":")[1].strip())
                        elif line.startswith("----------------"):
                            break
                            
                    total_docs += 1
                    total_words += word_count
                    category_counts[topic_dir.name] += 1
                    total_quality_score += quality_score
                    
                except Exception as e:
                    print(f"Error reading {txt_file}: {e}")

    if total_docs == 0:
        print("No documents found in the dataset.")
        return

    avg_words = total_words / total_docs
    avg_score = total_quality_score / total_docs
    # GPT-style Tokenizer heuristic (~1.3 tokens per word)
    est_tokens = int(total_words * 1.3)

    print("\n" + "="*40)
    print("Dataset Summary")
    print("="*40)
    print(f"Total Documents: {total_docs:,}")
    print(f"Total Words: {total_words:,}")
    print(f"Estimated Tokens: {est_tokens:,}")
    print(f"Average Words per Doc: {avg_words:.0f}")
    print(f"Average Quality Score: {avg_score:.2f}/1.0")
    
    print("\nDocuments per Category:")
    for cat, count in sorted(category_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"  - {cat}: {count}")
        
    print("\n" + "="*40)
    print("Corpus Readiness Evaluation")
    print("="*40)
    
    # Evaluations
    print("Scratch Transformer Training: ", end="")
    if est_tokens > 10_000_000:
        print("Sufficient. (10M+ tokens is an acceptable start for a tiny domain-specific model).")
    elif est_tokens > 1_000_000:
        print("Borderline. (1M tokens is okay for a very small BPE/Transformer experiment, but likely undertrained).")
    else:
        print(f"Insufficient. (Aim for >1M tokens. Currently at {est_tokens:,}).")
        
    print("\nRAG (Retrieval-Augmented Generation): ", end="")
    if total_docs > 500:
        print("Sufficient. (Excellent size for chunking into a Vector DB like Chroma/FAISS).")
    else:
        print("Borderline. (Add more sources to build a comprehensive knowledge base).")
        
    print("\nDomain Question Answering (Fine-Tuning): ", end="")
    if est_tokens > 500_000:
        print("Sufficient. (Can be used to generate synthetic Q&A pairs for fine-tuning).")
    else:
        print("Insufficient. (Need more depth across topics).")

    print("\n" + "="*40)
    print("Recommended Additional Sources")
    print("="*40)
    print("To maximize educational coverage and hit >1M tokens, consider adding:")
    print("1. NISM (National Institute of Securities Markets) free workbooks.")
    print("2. RBI Financial Literacy PDFs (rbi.org.in/financialeducation).")
    print("3. Investopedia's Investing Basics syllabus pages.")
    print("4. Mutual fund SID (Scheme Information Documents) - risk sections only.")
    print("5. Project Gutenberg (classic public domain books on economics/investing).")
    print("========================================\n")

if __name__ == "__main__":
    generate_summary()
