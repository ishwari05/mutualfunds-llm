# MutualFund-LLM

[![Python Version](https://img.shields.io/badge/python-3.9%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Status](https://img.shields.io/badge/status-Active-brightgreen)](#)
[![Built From Scratch](https://img.shields.io/badge/built-from--scratch-orange)](#)
[![Benchmark](https://img.shields.io/badge/benchmark-52%20questions-blueviolet)](#benchmark-results)

---

> **MutualFund-LLM** is an open-source domain-specific learning system for Indian mutual fund education. It is built from scratch using a custom dataset, a byte-level BPE tokenizer, a miniature GPT-style transformer, and a retrieval-augmented generation pipeline implemented without pretrained APIs or external vector store engines.

## Table of Contents

1. [Project Description](#project-description)
2. [Motivation](#motivation)
3. [Features](#features)
4. [Architecture Diagram](#architecture-diagram-mermaid)
5. [End-to-End Pipeline Diagram](#end-to-end-pipeline-diagram)
6. [Folder Structure](#folder-structure)
7. [Dataset Collection Pipeline](#dataset-collection-pipeline)
8. [Data Cleaning Pipeline](#data-cleaning-pipeline)
9. [Tokenizer Architecture](#tokenizer-architecture)
10. [Transformer Architecture](#transformer-architecture)
11. [RAG Pipeline](#rag-pipeline)
12. [Vector Database Explanation](#vector-database-explanation)
13. [Training Pipeline](#training-pipeline)
14. [Hyperparameters](#hyperparameters)
15. [Evaluation Methodology](#evaluation-methodology)
16. [Benchmark Results](#benchmark-results)
17. [Sample Questions and Outputs](#sample-questions-and-outputs)
18. [Installation](#installation)
19. [Dataset Preparation](#dataset-preparation)
20. [Training Instructions](#training-instructions)
21. [Evaluation Instructions](#evaluation-instructions)
22. [Demo Instructions](#demo-instructions)
23. [Project Structure](#project-structure)
24. [Challenges Faced](#challenges-faced)
25. [Lessons Learned](#lessons-learned)
26. [Limitations](#limitations)
27. [Future Work](#future-work)
28. [Screenshots](#screenshots)
29. [Contributors](#contributors)
30. [License](#license)
31. [Citation](#citation)
32. [Acknowledgements](#acknowledgements)

---

## Project Description

MutualFund-LLM is a full-stack research repository for building a financial education assistant focused on mutual funds, retirement planning, taxation, risk management, and investment basics.

This project demonstrates how to:

- collect and clean domain-specific financial text,
- train a tokenizer from scratch,
- build a tiny transformer model in PyTorch,
- implement a retrieval-augmented generation (RAG) pipeline,
- evaluate end-to-end performance with domain benchmarks,
- and deliver an interactive CLI demo.

The project is designed for ML engineers, recruiters, open-source contributors, and financial technology practitioners who want a reproducible pipeline with transparent components.

## Motivation

In India, retail investors still struggle to find reliable, simple explanations for mutual fund concepts. Generic language models either:

- provide overly broad responses,
- rely on pretrained weights with restrictive licenses,
- hallucinate finance-specific terms,
- and lack local domain knowledge.

MutualFund-LLM is motivated by the need for an explainable educational assistant that is:

- domain-focused,
- data-driven,
- built from scratch,
- reproducible,
- and independent of external LLM and vector database providers.

## Features

| Feature | Description |
|---|---|
| Custom dataset pipeline | Crawls, cleans, dedupes, and compiles Indian mutual fund and finance material. |
| From-scratch tokenizer | ByteLevel BPE tokenizer trained on the final corpus. |
| DIY transformer | GPT-style decoder model implemented in pure PyTorch. |
| Scratch vector DB | TF-IDF-based retrieval without FAISS, Chroma, or external embedder. |
| RAG pipeline | Retrieval + prompt construction + generation for context-aware answers. |
| Evaluation suite | 52-question benchmark with retrieval, generation, and repetition metrics. |
| Lightweight demo | CLI assistant for direct question answering. |
| Open-source ready | MIT license and structured documentation for contributors. |

## Architecture Diagram (Mermaid)

```mermaid
flowchart LR
  A[Web Data Sources]
  B[Site Crawler]
  C[Raw JSON Corpus]
  D[Cleaning Pipeline]
  E[Final Corpus (416 files)]
  F[Tokenizer Training]
  G[Chunker]
  H[Vector DB]
  I[Dataset Binarization]
  J[MiniGPT Training]
  K[Retriever]
  L[RAG Pipeline]
  M[Demo / Evaluation]

  A --> B --> C --> D --> E
  E --> F --> TOKENIZER[Tokenization]
  E --> G --> H
  H --> K
  E --> I --> J
  J --> L
  K --> L --> M
```

## End-to-End Pipeline Diagram

```mermaid
flowchart TB
  subgraph Data Pipeline
    CQ[Crawler & Collection] --> CN[Cleaning & Deduplication]
    CN --> FC[Final Corpus]
    FC --> TK[Tokenizer Training]
    FC --> CH[Chunking]
    CH --> VD[Vector DB Build]
    FC --> DB[Dataset Preparation]
  end

  subgraph Model Pipeline
    DB --> TR[Transformer Training]
    TR --> CK[Checkpoint Saved]
  end

  subgraph Serving Pipeline
    CK --> RP[RAG Pipeline]
    VD --> RP
    RP --> DM[Demo & Evaluation]
  end
```

## Folder Structure

```text
mutualfund-llm/
├── data/
│   ├── raw/              # raw crawled JSON sources
│   ├── cleaned/          # cleaned intermediate documents
│   ├── final_corpus/     # curated training corpus
│   ├── chunks/           # chunked text for retrieval
│   ├── processed/        # binary train/val + vector database
│   └── reports/          # dataset and benchmark reports
├── tokenizer/            # tokenizer training and saved tokenizer files
├── model/                # transformer implementation and training
├── rag/                  # retrieval, chunking, and RAG orchestration
├── eval/                 # evaluation scripts and benchmarks
├── scripts/              # data collection, cleaning, and preprocess tools
├── checkpoints/          # trained model checkpoints
├── demo.py               # command-line demo interface
├── requirements.txt      # Python dependency manifest
└── README.md             # project overview
```

## Dataset Collection Pipeline

This repository collects domain-specific content from finance and mutual fund sources, then converts it into a usable training corpus.

### Web Sources

The pipeline is seeded with high-value Indian finance sources and verified educational pages, including:

- mutual fund provider pages,
- investment education blogs,
- regulatory and industry content,
- glossary and FAQ content.

### Collection Strategy

- `scripts/site_crawler.py` performs site crawling using `requests` + `BeautifulSoup`.
- Crawls are limited by polite delays and controlled depth.
- The corpus is saved as raw JSON in `data/raw/json/`.
- Source metadata and original URLs are preserved for auditability.

### Corpus Metrics

| Asset | Value |
|---|---|
| Raw JSON files crawled | 449 |
| Final cleaned documents | 416 |
| Estimated final tokens | ~612K |
| Average words per document | 1,131 |

### Why this matters

Collecting domain-specific content ensures the model learns terminology, investment workflows, and Indian regulatory context instead of generic conversational text.

## Data Cleaning Pipeline

Data cleaning is a multi-stage process that turns noisy crawled pages into a high-quality final corpus.

### Steps in the cleaning pipeline

1. HTML and boilerplate removal
2. Exact duplicate elimination by SHA-256 hashing
3. Paragraph-level noise filtering
4. Digit and alpha ratio checks to remove tables and NAV listings
5. Length threshold enforcement
6. Near-duplicate removal using TF-IDF cosine similarity

### Key scripts

- `scripts/advanced_cleaning_pipeline.py`
- `scripts/build_final_corpus.py`

### Filtering rules

| Stage | Purpose |
|---|---|
| HTML cleanup | Remove tags, scripts, CSS, and clutter |
| Boilerplate filter | Remove disclaimers, navigation, and repeated site chrome |
| Noise detection | Remove price tables, calculators, and numeric-heavy sections |
| Exact dedupe | Prevent duplicate documents in the corpus |
| Near dedupe | Remove semantically redundant documents |

### Output

The final effect of the cleaning pipeline is a dataset that is:

- high quality,
- domain relevant,
- low in duplicate content,
- and ready for tokenizer and model training.

## Tokenizer Architecture

The project uses a custom byte-level BPE tokenizer trained from scratch.

### Tokenizer Design

- Tokenizer type: `ByteLevelBPETokenizer`
- Vocabulary size: `8,000`
- Minimum token frequency: `2`
- Special tokens: `<pad>`, `<unk>`, `<bos>`, `<eos>`
- Training source: `data/final_corpus/*.txt`
- Output path: `tokenizer/mutualfund_tokenizer.json`

### Why ByteLevel BPE?

Byte-level BPE provides:

- robust handling of symbols and punctuation,
- stable behavior on English and pseudo-English financial terms,
- a compact vocab size that fits a lightweight model.

### Tokenizer example

```python
from tokenizers import Tokenizer

tokenizer = Tokenizer.from_file('tokenizer/mutualfund_tokenizer.json')
encoded = tokenizer.encode('What is SIP and NAV in mutual funds?')
print(encoded.tokens)
print(encoded.ids)
```

### Training command

```bash
python tokenizer/train_tokenizer.py
```

## Transformer Architecture

The model is a miniature GPT-style decoder-only transformer implemented with PyTorch.

### Model summary

- Vocabulary size: `8,000`
- Maximum context length: `512` tokens
- Embedding dimension: `128`
- Attention heads: `4`
- Transformer layers: `2`
- Dropout (train): `0.3`
- Total parameters: ~2 million

### Module breakdown

- `MiniGPT`: model wrapper
- `token_embedding`: token embeddings
- `position_embedding`: position embeddings
- `Block`: transformer block containing attention and MLP
- `CausalSelfAttention`: masked self-attention for autoregressive decoding
- `MLP`: feed-forward network with GELU activation
- `lm_head`: linear projection to vocabulary logits

### Forward pass diagram

```mermaid
flowchart TD
  InputTokens[Input token IDs] --> TokenEmbed[Token Embedding]
  PositionIDs[Position IDs] --> PosEmbed[Position Embedding]
  TokenEmbed --> Add[Add token + position]
  PosEmbed --> Add
  Add --> Block1[Block 1]
  Block1 --> Block2[Block 2]
  Block2 --> LN[LayerNorm]
  LN --> Head[LM Head]
  Head --> Output[Logits]
```

### Implementation details

- Attention uses causal masking with `torch.tril`.
- MLP expands to `4 * n_embd` followed by GELU.
- Loss uses `F.cross_entropy` with label smoothing set in the model.

### Training command

```bash
python -m model.train
```

## RAG Pipeline

The retrieval-augmented generation pipeline is designed to combine knowledge retrieval with model generation.

### Core components

- `rag/chunker.py`: split cleaned documents into overlapping chunks.
- `rag/vector_store.py`: build a scratch TF-IDF vector store.
- `rag/retriever.py`: search top-k relevant chunks for a query.
- `rag/rag_pipeline.py`: construct context-aware prompts and generate answers.

### RAG flow

1. **Query**: user asks a question.
2. **Retrieve**: `DocumentRetriever` performs TF-IDF search.
3. **Context build**: selected chunks are concatenated with source metadata.
4. **Prompt**: the prompt asks the model to answer only using retrieved context.
5. **Generate**: `MiniGPTGenerator` produces the final response.
6. **Post-process**: final answer is cleaned and truncated to complete sentences.

### Prompt template

```text
### Context:
[Source 1: ...]
... retrieved chunk text ...

### Task:
Answer ONLY using the context.

Question: <user query>

Answer:
```

### RAG advantages

- reduces hallucination by grounding generation in retrieved knowledge,
- allows a lightweight model to cover a broader domain,
- keeps all computation self-contained within the repository.

## Vector Database Explanation

The vector database is implemented from scratch using TF-IDF and cosine similarity.

### How it works

- Tokenize chunk text with a lowercase word-level regex.
- Build a sorted vocabulary from all chunks.
- Compute IDF for every term: `log((N + 1)/(df + 1)) + 1`.
- Compute TF-IDF vectors for each chunk.
- Use cosine similarity to rank chunks for a query.
- Save the vector store as a pickle file in `data/processed/vector_db.pkl`.

### Why this design?

- avoids external vector engines,
- keeps the retrieval pipeline transparent,
- enables auditability and simple debugging,
- is sufficient for domain-specific retrieval over a moderate corpus.

### Vector DB stats

| Metric | Value |
|---|---|
| Chunks indexed | 1,607 (approx.) |
| Vocabulary size | ~10,000 words |
| Chunk size | 400 words |
| Chunk overlap | 80 words |

## Training Pipeline

The training pipeline is a sequence of dataset preparation, training, and checkpointing steps.

### Data preparation

- `scripts/prepare_dataset.py` loads the final corpus.
- Text files are concatenated and encoded with the tokenizer.
- Token IDs are split into training and validation binaries.
- Binaries are saved to `data/processed/train.bin` and `data/processed/val.bin`.

### Training loop

- Batch size: `16`
- Sequence length: `512`
- Learning rate: `3e-4`
- Weight decay: `0.1`
- Warmup iterations: `200`
- Max iterations: `5,000`
- Eval interval: every `250` steps
- Early stopping patience: `5` validation checks
- Gradient clipping: `1.0`

### Checkpointing

- The model saves the best checkpoint to `checkpoints/mutualfund_gpt.pt`.
- A new checkpoint is written whenever validation loss improves.
- Training stops early if validation loss does not improve for `5` evaluations.

### Learning rate schedule

The schedule uses linear warmup followed by cosine decay:

- start at `0` and warm up to `3e-4` over `200` iterations,
- cosine decays from `3e-4` to `3e-5` over the remaining iterations.

## Hyperparameters

| Component | Parameter | Value |
|---|---|---|
| Tokenizer | vocab_size | `8,000` |
| Tokenizer | min_frequency | `2` |
| Transformer | block_size | `512` |
| Transformer | n_embd | `128` |
| Transformer | n_head | `4` |
| Transformer | n_layer | `2` |
| Transformer | dropout | `0.3` |
| Training | batch_size | `16` |
| Training | max_iters | `5,000` |
| Training | eval_interval | `250` |
| Training | warmup_iters | `200` |
| Training | weight_decay | `0.1` |
| Training | clip_grad_norm | `1.0` |
| RAG | top_k retrieval | `3` |
| Generator | max_new_tokens | `80` |
| Generator | temperature | `0.5` |
| Generator | top_k sampling | `30` |

## Evaluation Methodology

Evaluation measures retrieval success and generation behavior for a fixed benchmark.

### Benchmark design

- `eval/test_questions.py` runs a 52-question evaluation.
- Questions cover SIP, mutual funds, ETFs, debt funds, taxation, risk, portfolio review, and fund metrics.
- The benchmark tracks:
  - retrieval success,
  - valid generation,
  - empty outputs,
  - repeated sentences,
  - latency,
  - average answer length.

### Metrics

- **Retrieval Success**: whether the TF-IDF retriever returned relevant chunks.
- **Valid Generation**: whether the model produced a substantive answer.
- **Empty Answer**: a fallback response used when generation fails.
- **Loop Detection**: repeated sentence or token detection.
- **Latency**: end-to-end response time per query.

### Benchmark report

- The result is saved to `eval/benchmark_report.md`.
- The report includes per-question retrieval and generation status plus summary metrics.

## Benchmark Results

The current public benchmark results are based on the available evaluation report.

| Metric | Result |
|---|---|
| Questions evaluated | `52` |
| Retrieval success | `52 / 52` (100%) |
| Valid generation | `39 / 52` (75%) |
| Empty answers | `13 / 52` |
| Loops / repetitions | `0 / 52` (0%) |
| Average answer length | `48.6` words |
| Average latency | `1.68` seconds/question |

<details>
<summary>Read the full benchmark summary</summary>

```text
================================================================================
EVALUATION METRICS
================================================================================
Total Questions:       52
Retrieval Success:     52/52 (100.0%)
Valid Generations:     39/52 (75.0%)
Empty Answers:         13/52
Loops/Repetitions:     0/52 (0.0%)
Average Answer Length: 48.6 words
Average Latency:       1.68 seconds/query
================================================================================
```

</details>

## Sample Questions and Outputs

> These examples show how the trained pipeline responds to practical mutual fund questions.

### Example 1

**Question:** What is SIP?

**Expected answer:**

> A Systematic Investment Plan (SIP) allows an investor to invest a fixed amount periodically into a mutual fund scheme. It helps average the purchase cost over market cycles and reduces exposure to timing risk.

### Example 2

**Question:** How are equity funds taxed?

**Expected answer:**

> Equity funds are subject to Long Term Capital Gains (LTCG) tax at 10% on gains above ₹1 lakh if units are held for more than one year. Short Term Capital Gains (STCG) on equity funds redeemed within one year are taxed at 15%.

### Example 3

**Question:** What is NAV?

**Expected answer:**

> Net Asset Value (NAV) is the per-unit value of a mutual fund and is calculated as the total market value of fund assets minus liabilities, divided by the number of outstanding units.

### Example 4

**Question:** How does inflation affect investments?

**Expected answer:**

> Inflation erodes purchasing power, so investors should choose investments that can generate returns above the inflation rate. Equity and diversified mutual funds can help protect real returns over the long term.

<details>
<summary>More sample questions</summary>

- What is the difference between SIP and lumpsum?
- What is a debt mutual fund?
- What is expense ratio?
- What is asset allocation?
- What is ELSS?

</details>

## Installation

### Prerequisites

- Python `3.9+`
- `git`
- `pip`
- Optional: CUDA-enabled GPU for training

### Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Notes

- `requirements.txt` includes optional packages for expanded tooling.
- Core pipeline dependencies are:
  - `torch`
  - `numpy`
  - `tokenizers`
  - `beautifulsoup4`
  - `requests`
  - `scikit-learn`

If you prefer a minimal install, only install the packages required for the paths you intend to run.

## Dataset Preparation

### Step 1: Build the final corpus

```bash
python scripts/build_final_corpus.py
```

This command:

- reads cleaned text from source directories,
- removes duplicates,
- filters noisy or numeric-heavy content,
- writes the final cleaned corpus to `data/final_corpus/`,
- saves a report to `data/reports/final_dataset_report.json`.

### Step 2: Train the tokenizer

```bash
python tokenizer/train_tokenizer.py
```

### Step 3: Prepare training binaries

```bash
python scripts/prepare_dataset.py
```

This saves binary token streams to:

- `data/processed/train.bin`
- `data/processed/val.bin`

## Training Instructions

### Step 1: Train the transformer

```bash
python -m model.train
```

### Step 2: Verify checkpoint

After training completes, confirm the checkpoint exists:

```bash
ls checkpoints/mutualfund_gpt.pt
```

### Optional: Adjust hyperparameters

Update parameters directly in `model/train.py` for:

- `BATCH_SIZE`
- `BLOCK_SIZE`
- `MAX_ITERS`
- `LEARNING_RATE`
- dropout and model dimensions in `model/model.py`

### Training validation

The script evaluates validation loss every `250` steps and saves the best checkpoint.

## Evaluation Instructions

### Run the benchmark suite

```bash
python -m eval.test_questions
```

### Review the report

The evaluation report is saved to:

```bash
cat eval/benchmark_report.md
```

### What the evaluation measures

- retrieval success from the scratch TF-IDF retriever,
- generation quality and coverage,
- empty or fallback responses,
- looped or repeated sentences,
- latency per query.

## Demo Instructions

### Run the interactive CLI demo

```bash
python demo.py
```

### Demo experience

- Enter a finance-related question.
- The pipeline retrieves supporting chunks.
- The model generates a response.
- Sources are displayed after the answer.

### Example session

```text
👤 You: What is a mutual fund?
🤖 Answer:
A mutual fund pools investor money and invests it across assets such as equities, debt, or hybrid schemes. Fund managers make allocation decisions based on scheme objectives.
```

## Project Structure

`mutualfund-llm` is organized into discrete, reusable modules:

### `data/`

- `raw/` - raw crawl output and source JSON
- `cleaned/` - intermediate cleaned documents
- `final_corpus/` - curated text files used for tokenizer and model training
- `chunks/` - chunked text for retrieval
- `processed/` - binary datasets and vector store
- `reports/` - dataset and evaluation reports

### `tokenizer/`

- `train_tokenizer.py` - builds and saves a byte-level BPE tokenizer
- `mutualfund_tokenizer.json` - saved tokenizer configuration

### `model/`

- `model.py` - transformer implementation
- `train.py` - training script with learning rate schedule and early stopping
- `generate.py` - generation utilities (support scripts)
- `dataset.py` - dataset helper logic

### `rag/`

- `chunker.py` - creates overlapping text chunks
- `vector_store.py` - scratch TF-IDF retrieval store
- `retriever.py` - query-to-chunk retrieval layer
- `rag_pipeline.py` - full RAG orchestration and prompt builder

### `eval/`

- `test_questions.py` - benchmark runner
- `evaluate.py` - evaluation helper utilities

### `scripts/`

- `build_final_corpus.py` - final corpus assembly and deduplication
- `advanced_cleaning_pipeline.py` - cleaning and noise detection pipeline
- `site_crawler.py` - web crawler for raw data collection

### Top-level utilities

- `demo.py` - CLI demo for interactive usage
- `requirements.txt` - dependency manifest
- `README.md` - project documentation
- `config.yaml` - configuration reference

## Challenges Faced

- Building a domain-specific dataset that is both clean and representative of investment education.
- Avoiding pretrained language models while still producing coherent financial responses.
- Keeping the tokenizer compact without losing specialized finance vocabulary.
- Implementing retrieval and ranking logic without external vector store libraries.
- Balancing model size with training speed and resource constraints.

## Lessons Learned

- Data quality has a larger impact than model size for narrow-domain problems.
- A small transformer can answer structured finance questions if supported by strong retrieval.
- Transparent pipelines are easier to debug than opaque end-to-end stacks.
- Simple engineering decisions such as early stopping and cosine-based deduplication make training more robust.
- Reproducible scripts and clear folder organization accelerate collaboration.

## Limitations

- The model is small (`~2M parameters`) and not designed for general-purpose reasoning.
- Response quality depends heavily on the retrieval corpus.
- The current NLU is not instruction-tuned; outputs may be terse or stylistically uneven.
- The system uses TF-IDF retrieval instead of learned embeddings, which limits semantic generalization.
- There is no web UI or API endpoint bundled in the core pipeline yet.

## Future Work

- Scale the transformer to a deeper architecture with more attention layers.
- Add instruction tuning with curated question-answer pairs.
- Replace TF-IDF with lightweight learned embeddings or a hybrid retriever.
- Add a Streamlit or FastAPI front-end for production demos.
- Implement unit tests and continuous integration.
- Add more finance subdomains such as SIP calculators, goal-based planning, and fund comparison.

## Screenshots

> Screenshots help reviewers quickly understand how the CLI interface, model output, and retrieval flow look in practice.

<details>
<summary>Available screenshots</summary>

- `docs/screenshots/cli-demo.png` (recommended)
- `docs/screenshots/benchmark-report.png` (recommended)

</details>

```text
╔══════════════════════════════════════════════════════════════╗
║          💰  MUTUAL FUND AI ASSISTANT  💰                    ║
║          Built from scratch · No pretrained models          ║
╠══════════════════════════════════════════════════════════════╣
║  Ask anything about: SIPs · NAV · ETFs · ELSS · Bonds       ║
║  Expense Ratios · Risk · Asset Allocation · Taxation         ║
╚══════════════════════════════════════════════════════════════╝
```

> Add your own screenshot files under `docs/screenshots/` and update this section with image references.

## Contributors

- Core maintainer: `@mutualfund-llm`
- Open-source contributors: welcome via pull requests and issue contributions

## License

This project is released under the [MIT License](LICENSE).

## Citation

If you use this repository in research or a portfolio, please cite it as:

```bibtex
@misc{mutualfundllm2026,
  title = {MutualFund-LLM: A Domain-Specific Mutual Fund Language Model},
  author = {MutualFund-LLM Contributors},
  year = {2026},
  howpublished = {\url{https://github.com/<username>/mutualfund-llm}},
  note = {Open-source repo for finance education with an end-to-end RAG pipeline},
}
```

## Acknowledgements

- The open source community for `PyTorch`, `tokenizers`, `scikit-learn`, and `BeautifulSoup`.
- Financial education sources and document authors whose content formed the dataset.
- Early reviewers and contributors who helped shape the data pipeline, model design, and evaluation framework.

---

### Notes

- This README is intentionally detailed for recruiters, ML engineers, and contributors.
- The repository is designed to be a practical example of building a domain-specific LLM pipeline from scratch.
