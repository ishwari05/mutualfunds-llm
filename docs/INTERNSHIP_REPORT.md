# Internship Report
# Building an Investment Education Large Language Model from Scratch

## Cover Page

<div align="center">

# Building an Investment Education Large Language Model from Scratch

### A Capstone / Internship Report

Submitted in partial fulfillment of the requirements for the degree of

Bachelor of Technology in Computer Science and Engineering

Submitted by

<strong>Your Name</strong>

Department of Computer Science and Engineering

<strong>Your College / University Name</strong>

Month Year

</div>

---

## Certificate

<div align="center">

<strong>Certificate</strong>

This is to certify that <strong>Your Name</strong> has successfully completed the internship/project titled

<strong>Building an Investment Education Large Language Model from Scratch</strong>

under my supervision at <strong>Organization / Institute Name</strong>.

This report is a genuine record of the work carried out by the student.

<br>

<strong>Signature</strong><br>
Name: ____________________<br>
Designation: ____________________<br>
Date: ____________________

</div>

---

## Declaration

I hereby declare that the work presented in this report entitled

<strong>Building an Investment Education Large Language Model from Scratch</strong>

is my own work carried out during my internship/project period under the guidance of <strong>Guide Name</strong>.

I further declare that this report has not been submitted previously for any degree or diploma.

<br>

<strong>Student Name</strong><br>
Date: ____________________

---

## Acknowledgement

I would like to express my sincere gratitude to my mentor, faculty members, and project guide for their constant guidance, support, and encouragement throughout this internship/project. Their constructive feedback helped me improve both the technical quality and the clarity of this work.

I am especially thankful to my family and peers for their continuous motivation. This project gave me the opportunity to explore the end-to-end development of a domain-specific large language model, from data collection to model training and evaluation. The experience significantly strengthened my understanding of natural language processing, deep learning, and software architecture.

---

## Abstract

This report presents the design, implementation, and evaluation of an Investment Education Large Language Model built entirely from scratch using PyTorch. The project focused on developing a domain-specific language model for mutual funds, investment concepts, taxation, retirement planning, and financial education. Unlike many modern systems that depend on pretrained foundation models, this project implemented each stage manually, including web data collection, document cleaning, corpus construction, tokenizer training, transformer architecture development, training, retrieval-augmented generation, and evaluation.

The report documents the complete journey of building the system, from an initial small dataset with poor generation quality to a more structured corpus supported by a custom crawler, improved cleaning pipeline, byte-level BPE tokenizer, GPT-style decoder transformer, and retrieval-based answer generation framework. The final system is intended to serve as an educational assistant for users seeking plain-language explanations of investment-related topics.

The work demonstrates the practical importance of high-quality domain data, robust preprocessing, and careful evaluation in the development of language models for specialized applications. It also highlights the challenges associated with building such systems from scratch, including overfitting, repetitive generation, dataset quality issues, and retrieval limitations.

The report concludes with the achievements of the project, the limitations observed, and future directions such as instruction tuning, dense retrieval, larger transformer models, and deployment as a web or API-based application.

---

## Table of Contents

1. [Introduction](#chapter-1-introduction)
2. [Literature Review](#chapter-2-literature-review)
3. [Problem Statement](#chapter-3-problem-statement)
4. [Overall System Architecture](#chapter-4-overall-system-architecture)
5. [Dataset Collection](#chapter-5-dataset-collection)
6. [Dataset Cleaning](#chapter-6-dataset-cleaning)
7. [Corpus Building](#chapter-7-corpus-building)
8. [Tokenizer](#chapter-8-tokenizer)
9. [Transformer](#chapter-9-transformer)
10. [Training Pipeline](#chapter-10-training-pipeline)
11. [Retrieval-Augmented Generation](#chapter-11-retrieval-augmented-generation)
12. [Evaluation](#chapter-12-evaluation)
13. [Challenges](#chapter-13-challenges)
14. [Results](#chapter-14-results)
15. [Future Work](#chapter-15-future-work)
16. [Conclusion](#chapter-16-conclusion)
17. [References](#references)
18. [Appendix](#appendix)

---

# Chapter 1: Introduction

## 1.1 Introduction

Natural Language Processing (NLP) is a subfield of artificial intelligence that enables machines to understand, interpret, and generate human language. In recent years, large language models (LLMs) have transformed NLP by demonstrating strong capabilities in summarization, question answering, translation, reasoning, and generation. These systems are now widely used in education, healthcare, legal analysis, search, coding, and customer support.

The rapid growth of LLMs has also created new opportunities for domain-specific applications. In fields such as finance, law, and medicine, generic language models often fail to provide reliable and context-aware outputs because they lack specialized training data. This motivates the development of domain-specific models that are trained on curated, high-quality content and designed for specific use cases.

This project focuses on investment education. The goal is to create a language model that can explain mutual funds, taxation, SIPs, ETFs, risk, diversification, and related investment concepts in a simple and educational manner. The project was implemented entirely from scratch without relying on pretrained language models.

## 1.2 Objective

The main objective of this project is to build a domain-specific educational language model for investment-related content using only manually implemented components. The project aims to:

- collect and clean financial education data,
- create a high-quality corpus,
- train a tokenizer from scratch,
- implement a GPT-style decoder-only transformer,
- build a retrieval-augmented generation system,
- and evaluate the outputs through a custom benchmark.

## 1.3 Technical Explanation

The system is built around a pipeline that begins with data collection and ends with interactive question answering. The workflow includes:

1. Collecting raw data from websites and documents.
2. Cleaning and filtering the text to remove noise.
3. Building a canonical dataset.
4. Training a byte-level BPE tokenizer.
5. Preparing tokenized training data.
6. Training a miniature GPT-style transformer.
7. Building a retrieval layer using TF-IDF.
8. Generating answers with retrieval augmentation.

This architecture allows the system to combine generative capabilities with retrieval-based grounding, which is important in a domain where factual reliability matters.

## 1.4 Implementation Details

The implementation was completed in Python using PyTorch and supporting libraries such as BeautifulSoup, requests, scikit-learn, and tokenizers. The project structure was organized by functional modules for data collection, cleaning, tokenization, modeling, retrieval, evaluation, and demonstration.

## 1.5 Summary

This chapter introduced the motivation, objectives, and scope of the project. The next chapter reviews prior work and related concepts in language modeling, transformers, and retrieval-based generation.

---

# Chapter 2: Literature Review

## 2.1 Introduction

The evolution of language modeling has been shaped by several generations of neural architectures. Early approaches were based on statistical methods, while later systems used recurrent neural networks, long short-term memory (LSTM) networks, and finally transformers.

## 2.2 Language Models

A language model learns the probability distribution of sequences of tokens. In simple terms, given a sequence of words or tokens, it learns to estimate the next token. This ability forms the basis of text generation, summarization, and question answering.

## 2.3 RNN and LSTM

Recurrent neural networks were among the earliest neural language models. They processed sequences step by step and maintained hidden states. However, they suffered from vanishing gradients and difficulty capturing long-range dependencies. LSTM networks addressed this issue through gating mechanisms but remained slower and less parallelizable than transformer-based architectures.

## 2.4 Transformers

The transformer architecture introduced by Vaswani et al. replaced recurrence with self-attention. Self-attention allows every token to attend to every other token in the sequence, enabling better modeling of long-range dependencies. This architecture formed the basis for modern large language models such as GPT, BERT, and T5.

## 2.5 Attention Mechanism

Attention computes similarity between query, key, and value vectors. This enables the model to focus on the most relevant parts of the input sequence. Multi-head attention extends this idea by using several attention heads in parallel, which allows the model to learn multiple representation subspaces.

## 2.6 GPT Architecture

The GPT family of models is based on a decoder-only transformer. These models are trained with a next-token prediction objective. The architecture is relatively simple and effective for autoregressive text generation.

## 2.7 Retrieval-Augmented Generation

Retrieval-Augmented Generation (RAG) combines retrieval and generation. Rather than relying solely on model weights, the system first retrieves relevant passages from an external or internal knowledge source and then uses those passages as context for generation. This approach improves factual grounding and interpretability.

## 2.8 Vector Search and Similarity

Vector search is used to identify text chunks that are semantically or statistically similar to a query. Traditional approaches use bag-of-words methods such as TF-IDF, while modern systems often use dense embeddings. This project uses a custom TF-IDF-based approach for transparency and ease of implementation.

## 2.9 Comparative Analysis

| Approach | Strengths | Weaknesses |
|---|---|---|
| RNN | Simple and sequential | Poor long-range modeling |
| LSTM | Better memory | Slower and less scalable |
| Transformer | Parallelizable and strong performance | Computationally expensive |
| GPT | Strong generative ability | Needs large-scale training |
| RAG | Improves grounding | Depends on retrieval quality |

## 2.10 Summary

The literature review shows that transformer-based architectures and retrieval-based systems are widely used for building modern language models. The project adapts these ideas to a small-scale, domain-specific, and explainable system.

---

# Chapter 3: Problem Statement

## 3.1 Introduction

Investment education is a high-value domain, yet it is often difficult for beginners to understand. Financial concepts such as SIPs, NAV, expense ratio, debt funds, and taxation require accurate and simple explanations. Existing general-purpose language models can answer some of these questions, but they may not be tailored to the Indian investment context or may hallucinate when uncertain.

## 3.2 Objectives

The objectives of the project are as follows:

- Build a domain-specific educational assistant for finance and mutual funds.
- Implement the complete pipeline manually without pretrained models.
- Use curated domain data to improve response quality.
- Evaluate the system on a benchmark of investment questions.
- Provide a reproducible and extensible research foundation.

## 3.3 Scope

The scope of the project includes web data collection, cleaning, corpus building, tokenizer training, transformer training, retrieval-based question answering, and evaluation. The system is designed as an educational assistant rather than a full financial advisory system.

## 3.4 Expected Outcomes

The expected outcomes include:

- a working from-scratch language model prototype,
- an improved corpus for finance education,
- a retrieval-based response system,
- and a reproducible experimentation framework.

## 3.5 Summary

The problem addressed by this project is the lack of a transparent, domain-specific, and educational investment assistant that is built from scratch and can be studied and extended by researchers.

---

# Chapter 4: Overall System Architecture

## 4.1 Introduction

The overall system architecture integrates data collection, cleaning, tokenization, modeling, retrieval, and generation into a coherent pipeline. The primary design principle is modularity, which allows each component to be tested and improved independently.

## 4.2 Architecture Diagram

```mermaid
flowchart TD
    A[Web Sources] --> B[Custom Crawler]
    B --> C[Raw Documents]
    C --> D[Cleaning Pipeline]
    D --> E[Final Corpus]
    E --> F[ByteLevel BPE Tokenizer]
    F --> G[Train/Val Binaries]
    G --> H[GPT-style Transformer]
    H --> I[Checkpoint]
    E --> J[Chunking]
    J --> K[TF-IDF Vector DB]
    K --> L[RAG Pipeline]
    I --> L
    L --> M[CLI Demo / Evaluation]
```

## 4.3 Architectural Explanation

- Web Sources provide raw educational content.
- The crawler collects documents from websites and PDF/HTML sources.
- The cleaning pipeline removes markup, boilerplate, duplicates, and noisy text.
- The final corpus becomes the training material for the tokenizer and transformer.
- The tokenizer converts text into token IDs.
- The transformer learns to predict the next token.
- The retrieval system stores and searches chunks for contextual grounding.
- The RAG system combines retrieval with generation to answer user queries.

## 4.4 Summary

The architecture follows a modular pipeline from data acquisition to interactive generation. Each component is designed to be independently maintainable and extensible.

---

# Chapter 5: Dataset Collection

## 5.1 Introduction

A high-quality dataset is critical for building any domain-specific language model. Since there was no readily available curated investment-education corpus, a custom data collection pipeline was developed.

## 5.2 Why a Custom Crawler Was Needed

Existing public datasets often lack domain specificity, financial accuracy, or the structure required for model training. A custom crawler was built to target educational and regulatory content relevant to investment education.

## 5.3 Supported Sources

The dataset collection process targeted:

- mutual fund provider content,
- investment education articles,
- regulatory websites,
- glossary pages,
- FAQs,
- and reference documents.

## 5.4 PDF and HTML Support

The collection system supports both HTML pages and PDF documents. HTML pages are parsed with structured extraction logic, while PDF documents are converted to readable text using extraction utilities.

## 5.5 Recursive Crawling

The crawler follows links recursively up to a defined depth. It applies rate limits and filtering rules to avoid excessive requests and irrelevant content.

## 5.6 Crawler Flowchart

```mermaid
flowchart TD
    A[Start] --> B[Seed URLs]
    B --> C[Fetch Page]
    C --> D[Parse Content]
    D --> E[Extract Links]
    E --> F[Filter Relevant Pages]
    F --> G[Save Raw Data]
    G --> H[Continue Crawl]
    H --> I[Stop Criteria Reached]
```

## 5.7 Implementation Details

The crawler uses request and parsing libraries to retrieve pages and extract content. It stores raw data in a structured directory for downstream cleaning and analysis.

## 5.8 Summary

The dataset collection phase established the foundation of the project. It enabled the system to build a domain-specific corpus rather than relying on generic text samples.

---

# Chapter 6: Dataset Cleaning

## 6.1 Introduction

Raw datasets often contain noise such as navigation menus, advertisements, duplicate paragraphs, disclaimers, tables, and markup artifacts. The cleaning pipeline was therefore designed to convert noisy content into a more usable corpus.

## 6.2 HTML Cleaning

HTML content was cleaned by removing tags, scripts, inline styles, and irrelevant markup. Only the structurally meaningful text was preserved.

## 6.3 Boilerplate Removal

Common site-specific boilerplate such as headers, footers, cookie messages, and social widgets were removed to improve text quality.

## 6.4 Duplicate Detection

Duplicate detection was performed using exact hash matching and near-duplicate analysis. This prevented repeated content from dominating the corpus.

## 6.5 Quality Filtering

The cleaning pipeline also applied thresholds based on word count, digit ratio, and alpha ratio. Documents with a high proportion of numbers, tables, or short fragments were discarded.

## 6.6 Cleaning Pipeline Diagram

```mermaid
flowchart TD
    A[Raw Documents] --> B[HTML / PDF Parsing]
    B --> C[Boilerplate Removal]
    C --> D[Noise Filtering]
    D --> E[Duplicate Removal]
    E --> F[Quality Scoring]
    F --> G[Clean Documents]
```

## 6.7 Before and After Example

| Stage | Example |
|---|---|
| Before | HTML tags, menus, footer text, repeated disclaimers |
| After | Plain text paragraphs describing mutual fund concepts |

## 6.8 Summary

Cleaning was a crucial step because the quality of the final model heavily depends on the quality of the training corpus.

---

# Chapter 7: Corpus Building

## 7.1 Introduction

After cleaning the raw documents, the next stage was to build a canonical final corpus. This corpus served as the main source for tokenizer training, model training, and retrieval.

## 7.2 Final Corpus Design

The final corpus contained documents categorized into investment-related topics such as mutual funds, bonds, taxation, retirement, risk management, ETFs, and glossary content.

## 7.3 Dataset Statistics

| Metric | Value |
|---|---:|
| Raw pages scraped | Placeholder |
| Cleaned documents | Placeholder |
| Final corpus size | Placeholder |
| Word count | Placeholder |
| Token count | Placeholder |
| Number of chunks | Placeholder |
| Vocabulary size | Placeholder |
| Model parameters | Placeholder |

## 7.4 Folder Hierarchy

```text
data/
  raw/
  cleaned/
  final_corpus/
  chunks/
  processed/
  reports/
```

## 7.5 Summary

The corpus builder created a normalized dataset that was suitable for both model training and retrieval-based applications.

---

# Chapter 8: Tokenizer

## 8.1 Introduction

Tokenization is the process of converting text into smaller units that the model can process. In this project, a ByteLevel BPE tokenizer was trained from scratch.

## 8.2 ByteLevel BPE

Byte-level BPE is a subword tokenization method that learns frequent patterns in text. It is effective for handling punctuation, unusual words, and domain-specific vocabulary.

## 8.3 Vocabulary Learning

The tokenizer learns a vocabulary by repeatedly merging the most frequent token pairs. This allows the model to represent common words and subwords efficiently.

## 8.4 Encoding and Decoding

The encoder converts text into token IDs, while the decoder converts IDs back into text. These steps are essential for training and inference.

## 8.5 Tokenizer Workflow Diagram

```mermaid
flowchart TD
    A[Raw Text] --> B[Byte-Level Preprocessing]
    B --> C[BytePair Merging]
    C --> D[Vocabulary Learning]
    D --> E[Tokenizer Model]
    E --> F[Encode Text]
    F --> G[Decode Tokens]
```

## 8.6 Advantages

- Handles domain words effectively.
- Produces compact representations.
- Works well with limited-domain corpora.

## 8.7 Summary

The tokenizer is an essential part of the system because it defines how text is represented before model training.

---

# Chapter 9: Transformer

## 9.1 Introduction

The core generative model used in this project is a GPT-style decoder-only transformer implemented in PyTorch. This architecture is widely used for autoregressive language modeling.

## 9.2 Embedding Layer

The model first maps token IDs to dense vector embeddings. These embeddings capture semantic and syntactic information.

## 9.3 Positional Embedding

Because transformers process tokens in parallel, positional embeddings are added so the model understands token order.

## 9.4 Masked Multi-Head Attention

The attention mechanism allows the model to look at earlier context while preventing it from seeing future tokens. This is achieved using causal masking.

## 9.5 Feed Forward Network

Each transformer block contains a feed-forward network that applies non-linear transformations to token representations.

## 9.6 Residual Connections and LayerNorm

Residual connections help with gradient flow, while LayerNorm stabilizes training.

## 9.7 Transformer Block Diagram

```mermaid
flowchart TD
    A[Input Embeddings] --> B[Positional Embedding]
    B --> C[Masked Multi-Head Attention]
    C --> D[Residual + LayerNorm]
    D --> E[Feed Forward Network]
    E --> F[Residual + LayerNorm]
    F --> G[Output]
```

## 9.8 Multi-Head Attention Diagram

```mermaid
flowchart TD
    A[Token Embeddings] --> B[QKV Projection]
    B --> C[Split Into Heads]
    C --> D[Scaled Dot-Product Attention]
    D --> E[Concatenate Heads]
    E --> F[Output Projection]
```

## 9.9 Mathematical Explanation

The attention operation can be written as:

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$

Causal masking ensures that the model only attends to previous positions in the sequence.

## 9.10 Summary

The transformer component is responsible for learning the statistical structure of the investment corpus and generating contextually relevant text.

---

# Chapter 10: Training Pipeline

## 10.1 Introduction

Training is the process of optimizing the model parameters so that it predicts the next token accurately. This section presents the training methodology used in the project.

## 10.2 Forward Pass

During a forward pass, the model processes token sequences and produces logits for the next token.

## 10.3 Loss Function

The training objective uses cross-entropy loss, which measures the discrepancy between predicted and target token distributions.

## 10.4 Backpropagation and Optimizer

Backpropagation computes gradients, and the AdamW optimizer updates the trainable parameters.

## 10.5 Training Techniques

The training pipeline uses:

- gradient clipping,
- dropout,
- label smoothing,
- warmup schedule,
- cosine decay,
- early stopping.

## 10.6 Training Flowchart

```mermaid
flowchart TD
    A[Initialize Model] --> B[Load Tokenized Data]
    B --> C[Forward Pass]
    C --> D[Compute Loss]
    D --> E[Backward Pass]
    E --> F[Optimizer Step]
    F --> G[Evaluate Validation Loss]
    G --> H{Improved?}
    H -->|Yes| I[Save Checkpoint]
    H -->|No| J[Continue / Early Stop]
    I --> K[End]
    J --> K
```

## 10.7 Summary

The training pipeline converted raw tokenized text into a usable generative model through iterative optimization and checkpointing.

---

# Chapter 11: Retrieval-Augmented Generation

## 11.1 Introduction

The RAG approach was used to improve factual grounding and reduce hallucination. Instead of relying solely on the transformer to answer from memory, the system first retrieves relevant chunks from a knowledge base.

## 11.2 Chunking

The cleaned corpus was divided into overlapping chunks to preserve context across paragraphs and improve retrieval relevance.

## 11.3 TF-IDF Retrieval

A custom TF-IDF vector database was built to represent each chunk as a numerical vector. When a query is received, the system computes similarity between the query and stored chunks.

## 11.4 Cosine Similarity

Cosine similarity measures the angle between two vectors. It is used to rank candidate chunks.

$$
\text{cosine similarity}(a,b) = \frac{a \cdot b}{\|a\|\|b\|}
$$

## 11.5 Prompt Construction

The retrieved chunks were combined into a prompt and passed to the MiniGPT generator, which produced an answer grounded in the retrieved context.

## 11.6 RAG Architecture Diagram

```mermaid
flowchart TD
    A[User Query] --> B[Retriever]
    B --> C[Top-K Chunks]
    C --> D[Prompt Builder]
    D --> E[MiniGPT Generator]
    E --> F[Answer]
```

## 11.7 Why TF-IDF Was Chosen

TF-IDF was chosen because it is transparent, efficient, and easy to implement from scratch without external embeddings or vector databases. It was suitable for a lightweight research prototype.

## 11.8 Summary

The RAG pipeline strengthened the system by combining retrieval and generation, making it more useful for educational question answering.

---

# Chapter 12: Evaluation

## 12.1 Introduction

Evaluation is essential to understand whether the system is actually useful. A benchmark suite was used to assess retrieval success, generation quality, repetition, and latency.

## 12.2 Benchmark Methodology

A set of finance-related questions was used to test the model and the retrieval pipeline. The evaluation tracked:

- retrieval accuracy,
- valid generation,
- empty responses,
- loop rate,
- average answer length,
- and latency.

## 12.3 Evaluation Metrics

| Metric | Description |
|---|---|
| Retrieval Accuracy | Whether relevant chunks were retrieved |
| Loop Rate | Whether the response repeated itself |
| Hallucination Rate | Whether the answer drifted from provided context |
| Average Answer Length | Output verbosity |
| Validation Loss | Training quality indicator |

## 12.4 Evaluation Pipeline Diagram

```mermaid
flowchart TD
    A[Question Set] --> B[Retrieval Layer]
    B --> C[Generation Layer]
    C --> D[Metrics Computation]
    D --> E[Benchmark Report]
```

## 12.5 Summary

Evaluation provided evidence of what worked well and where the system still needed improvement.

---

# Chapter 13: Challenges

## 13.1 Introduction

The development of the project involved several technical and research challenges. These challenges were not only implementation issues but also important lessons in data quality and model design.

## 13.2 Challenges Faced

| Challenge | Explanation | Solution |
|---|---|---|
| Small initial dataset | Early results were weak and overfit | Expanded and curated the corpus |
| Overfitting | The model memorized limited patterns | Improved regularization and more diverse data |
| Repetitive generation | The model repeated phrases or loops | Added stopping logic and better prompting |
| Low-quality data | Raw content contained boilerplate and noise | Built a stronger cleaning pipeline |
| Weak retrieval | Some queries returned irrelevant chunks | Improved chunking and ranking |
| Context window mismatch | The model could not fully use long context | Limited prompt size and improved chunk selection |
| Configuration mismatch | Training settings were not always stable | Tuned hyperparameters iteratively |

## 13.3 Summary

Each challenge contributed to a more robust and better-structured final implementation.

---

# Chapter 14: Results

## 14.1 Introduction

This chapter summarizes the improvements observed throughout the development process.

## 14.2 Before vs After Comparison

| Stage | Observation |
|---|---|
| Initial version | Small dataset, poor quality output, repetitive text |
| Intermediate version | Better corpus and improved cleaning |
| Final version | Better retrieval grounding, more structured answers |

## 14.3 Performance Summary

| Metric | Initial | Final |
|---|---:|---:|
| Dataset size | Placeholder | Placeholder |
| Corpus quality | Low | High |
| Tokenizer quality | Basic | Improved |
| Answer quality | Weak | Better |
| Retrieval effectiveness | Limited | Improved |

## 14.4 Summary

The project evolved from a simple proof-of-concept into a more complete educational AI system with structured data collection, retrieval, and evaluation.

---

# Chapter 15: Future Work

## 15.1 Introduction

Although the current project demonstrates a working from-scratch system, there is still substantial potential for improvement.

## 15.2 Recommended Directions

- Instruction tuning on curated QA pairs.
- Dense embeddings and hybrid retrieval.
- Larger transformer models.
- REST API deployment.
- Web-based UI development.
- Multi-turn conversation support.
- Better evaluation with human feedback.

## 15.3 Summary

Future work will focus on improving quality, scalability, and deployment readiness.

---

# Chapter 16: Conclusion

## 16.1 Introduction

This project successfully demonstrated how an investment education language model can be built from scratch using a modular pipeline of data collection, cleaning, tokenization, transformer training, retrieval augmentation, and evaluation.

## 16.2 Key Contributions

- Built a custom data collection system.
- Cleaned and structured a domain-specific corpus.
- Trained a byte-level BPE tokenizer.
- Implemented a GPT-style transformer from scratch.
- Built a retrieval-augmented generation system.
- Evaluated the pipeline on finance-related questions.

## 16.3 Final Reflection

The project demonstrates that a transparent, interpretable, and domain-specific model can be built without relying on pretrained foundation models. Although the current implementation is small-scale and research-oriented, it provides a strong foundation for future work.

## 16.4 Summary

The internship/project successfully achieved its objective of creating a working investment education LLM prototype from scratch and documenting the complete technical journey.

---

# References

American Psychological Association (APA) style references should be inserted here.

Example format:

- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. *Advances in Neural Information Processing Systems*.
- Radford, A., Narasimhan, K., Salimans, T., & Sutskever, I. (2018). Improving language understanding by generative pre-training.
- Lewis, P., Perez, E., Piktus, A., et al. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. *Advances in Neural Information Processing Systems*.

---

# Appendix

## A.1 Folder Structure

```text
mutualfund-llm/
├── data/
├── model/
├── rag/
├── tokenizer/
├── scripts/
├── eval/
├── docs/
└── README.md
```

## A.2 Configuration

| Parameter | Value |
|---|---|
| Python Version | 3.9+ |
| Framework | PyTorch |
| Tokenizer | ByteLevel BPE |
| Model Type | GPT-style Decoder Transformer |
| Retrieval | TF-IDF |

## A.3 Hyperparameters

| Parameter | Value |
|---|---|
| Vocabulary Size | 8000 |
| Block Size | 512 |
| Embedding Dimension | 128 |
| Attention Heads | 4 |
| Layers | 2 |
| Batch Size | 16 |
| Learning Rate | 3e-4 |
| Dropout | 0.3 |

## A.4 Commands

```bash
python scripts/build_final_corpus.py
python tokenizer/train_tokenizer.py
python scripts/prepare_dataset.py
python -m model.train
python -m eval.test_questions
python demo.py
```

## A.5 Dataset Statistics

| Metric | Value |
|---|---|
| Raw pages scraped | Placeholder |
| Cleaned documents | Placeholder |
| Final corpus size | Placeholder |
| Word count | Placeholder |
| Token count | Placeholder |
| Chunks | Placeholder |
| Vocabulary size | Placeholder |
| Model parameters | Placeholder |

## A.6 Screenshots Placeholder

![Dataset Collection Screenshot](../docs/screenshots/dataset.png)

![Folder Structure Screenshot](../docs/screenshots/folder_structure.png)

![Training Curve Screenshot](../docs/screenshots/training_curve.png)

![Evaluation Output Screenshot](../docs/screenshots/evaluation_output.png)

![Demo Screenshot](../docs/screenshots/demo.png)

![CLI Screenshot](../docs/screenshots/cli.png)

![Vector DB Screenshot](../docs/screenshots/vector_db.png)

![Tokenizer Screenshot](../docs/screenshots/tokenizer.png)

## A.7 Timeline Diagram

```mermaid
gantt
    title Project Timeline
    dateFormat  YYYY-MM-DD
    section Data Collection
    Crawl and collection :a1, 2026-01-01, 20d
    section Cleaning
    Cleaning and filtering :a2, 2026-01-21, 15d
    section Modeling
    Tokenizer and transformer :a3, 2026-02-06, 25d
    section RAG
    Retrieval and generation :a4, 2026-02-31, 15d
    section Evaluation
    Benchmarking and refinement :a5, 2026-03-17, 10d
```

---

## Final Note

This report documents the complete technical journey of building an investment education large language model from scratch. It is structured for academic submission, internship evaluation, and GitHub-based project presentation.
