# Architecture Overview

This document outlines the architecture of the Mutual Fund LLM project.

## Components

- `data/` - Data ingestion and preprocessing pipeline
- `tokenizer/` - Tokenizer training and vocabulary management
- `model/` - Transformer model implementation, dataset code, training loop, and generation utilities
- `rag/` - Retrieval-Augmented Generation pipeline components
- `app/` - Streamlit UI and FastAPI backend
- `eval/` - Evaluation and metric reporting utilities

## Data Flow

1. Raw documents are stored in `data/raw/`.
2. Documents are cleaned and stored in `data/cleaned/`.
3. Documents are chunked and saved in `data/chunks/`.
4. Chunked data is embedded and persisted into the vector store.
5. Queries are answered using retrieval and contextual generation.
