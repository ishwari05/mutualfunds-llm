"""
Evaluation script: tests 50 core finance questions across RAG pipeline
and measures generation quality, repetition, and retrieval success.

Run from project root:
    python -m eval.test_questions
"""

import logging
import sys
import time
from pathlib import Path
from collections import Counter

logging.basicConfig(level=logging.ERROR)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.retriever import DocumentRetriever
from rag.rag_pipeline import RAGPipeline

QUESTIONS = [
    # SIP & Investment Methods
    "What is SIP?",
    "How does a Systematic Investment Plan work?",
    "What is the difference between SIP and lumpsum?",
    "What is STP?",
    "How does Systematic Transfer Plan work?",
    "What is SWP?",
    "What are the benefits of Systematic Withdrawal Plan?",
    
    # Core Concepts
    "What is NAV?",
    "How is Net Asset Value calculated?",
    "What is a mutual fund?",
    "Who regulates mutual funds in India?",
    "What is an AMC?",
    "What does a fund manager do?",
    "What is a New Fund Offer (NFO)?",
    
    # Equity Funds
    "What are equity mutual funds?",
    "What is a large cap fund?",
    "What are mid cap funds?",
    "What is a small cap fund?",
    "What is ELSS?",
    "What are the tax benefits of Equity Linked Savings Scheme?",
    "What is an index fund?",
    "What is passive investing?",
    "What is an ETF?",
    "How is an ETF different from a mutual fund?",
    "What are sectoral or thematic funds?",
    
    # Debt Funds
    "What are debt mutual funds?",
    "What is a liquid fund?",
    "What are ultra short duration funds?",
    "What is credit risk in debt funds?",
    "What is interest rate risk in debt funds?",
    "What are gilt funds?",
    "What is Yield to Maturity (YTM)?",
    
    # Hybrid & Others
    "What are hybrid funds?",
    "What are aggressive hybrid funds?",
    "What are conservative hybrid funds?",
    "What is a balanced advantage fund?",
    
    # Risk & Return Metrics
    "What is diversification?",
    "How does inflation affect investments?",
    "What is asset allocation?",
    "What is expense ratio?",
    "Why does expense ratio matter?",
    "What is exit load?",
    "What is CAGR?",
    "What is XIRR?",
    "What is the difference between CAGR and XIRR?",
    "What is alpha in mutual funds?",
    "What is beta in mutual funds?",
    
    # Taxation & Portfolio
    "How are equity funds taxed?",
    "How are debt funds taxed?",
    "What is Long Term Capital Gains (LTCG) tax?",
    "What is Short Term Capital Gains (STCG) tax?",
    "How often should I review my portfolio?"
]

def check_repetition(text: str) -> bool:
    """Detect if text has looping tokens or repeated sentences."""
    if not text:
        return False
    # Check for character looping (e.g., 0000000)
    if "0000" in text or "////" in text:
        return True
    
    import re
    sentences = re.split(r'(?<=[.!?])\s+', text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
    
    if len(sentences) > 2:
        counts = Counter(sentences)
        if counts.most_common(1)[0][1] > 1:
            return True
            
    return False


def main():
    print("=" * 80)
    print("  INVESTMENT EDUCATION LLM — PHASE 6 EVALUATION (50 QUESTIONS)")
    print("=" * 80)

    print("Loading RAG pipeline...")
    pipeline = RAGPipeline(top_k=3)
    
    metrics = {
        "total": len(QUESTIONS),
        "retrieval_success": 0,
        "valid_generation": 0,
        "empty_generation": 0,
        "loops_detected": 0,
        "total_latency": 0,
        "total_words": 0
    }
    
    results_md = "# Evaluation Benchmark Results\n\n"
    results_md += "| Question | Retrieval Found | Generation Status | Answer Length | Loop Detected |\n"
    results_md += "| -------- | --------------- | ----------------- | ------------- | ------------- |\n"

    print("\nRunning Evaluation...\n")
    
    for idx, question in enumerate(QUESTIONS, 1):
        print(f"[{idx}/{len(QUESTIONS)}] {question}")
        
        t0 = time.time()
        result = pipeline.query(question)
        latency = time.time() - t0
        metrics["total_latency"] += latency
        
        has_sources = len(result.get("sources", [])) > 0
        answer = result["answer"]
        word_count = len(answer.split())
        
        if has_sources:
            metrics["retrieval_success"] += 1
            
        if word_count < 5:
            metrics["empty_generation"] += 1
            status = "Empty"
        else:
            status = "Generated"
            metrics["valid_generation"] += 1
            metrics["total_words"] += word_count
            
        loop = check_repetition(answer)
        if loop:
            metrics["loops_detected"] += 1
            loop_str = "Yes"
        else:
            loop_str = "No"
            
        results_md += f"| {question} | {'Yes' if has_sources else 'No'} | {status} | {word_count} | {loop_str} |\n"
        
    # Compile Metrics
    avg_latency = metrics["total_latency"] / metrics["total"]
    avg_length = metrics["total_words"] / max(1, metrics["valid_generation"])
    
    report = "\n" + "=" * 80 + "\n"
    report += "EVALUATION METRICS\n"
    report += "=" * 80 + "\n"
    report += f"Total Questions:       {metrics['total']}\n"
    report += f"Retrieval Success:     {metrics['retrieval_success']}/{metrics['total']} ({(metrics['retrieval_success']/metrics['total'])*100:.1f}%)\n"
    report += f"Valid Generations:     {metrics['valid_generation']}/{metrics['total']} ({(metrics['valid_generation']/metrics['total'])*100:.1f}%)\n"
    report += f"Empty Answers:         {metrics['empty_generation']}/{metrics['total']}\n"
    report += f"Loops/Repetitions:     {metrics['loops_detected']}/{metrics['total']} ({(metrics['loops_detected']/metrics['total'])*100:.1f}%)\n"
    report += f"Average Answer Length: {avg_length:.1f} words\n"
    report += f"Average Latency:       {avg_latency:.2f} seconds/query\n"
    report += "=" * 80 + "\n"
    
    print(report)
    
    with open("eval/benchmark_report.md", "w") as f:
        f.write(results_md + "\n\n## Summary\n```text\n" + report + "```\n")
        
    print(f"Detailed benchmark saved to eval/benchmark_report.md")


if __name__ == "__main__":
    main()
