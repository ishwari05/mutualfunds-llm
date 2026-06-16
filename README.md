# Mutual Fund LLM

![Python Version](https://img.shields.io/badge/python-3.9%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-Active-brightgreen)

## 📋 Project Overview

Mutual Fund LLM is a domain-specific language model project for the mutual fund sector. The system is designed to train a transformer-based model from scratch using mutual fund documents and data, then augment model responses with a Retrieval-Augmented Generation (RAG) pipeline backed by a vector database.

This repository is optimized for local development in VS Code and remote training on Google Colab using a T4 GPU.

## 🏗️ System Architecture

The architecture consists of:

- **Data ingestion and preprocessing** (`data/`)
- **Tokenizer training** (`tokenizer/`)
- **Model training and inference** (`model/`)
- **RAG pipeline components** (`rag/`)
- **Application interfaces** (`app/`)
- **Evaluation and benchmarking** (`eval/`)
- **Utility scripts** (`scripts/`)

The RAG system combines document chunking, embeddings, vector search, and context-aware generation.

## 📁 Folder Structure

```
mutualfund-llm/
├── data/
│   ├── raw/
│   ├── cleaned/
│   └── chunks/
├── tokenizer/
├── model/
├── rag/
├── app/
├── eval/
├── checkpoints/
├── notebooks/
├── scripts/
├── docs/
├── README.md
├── requirements.txt
├── .gitignore
├── setup.py
└── config.yaml
```

## 🔧 Folder Responsibilities

- `data/`: raw documents, cleaned text, and chunked content.
- `tokenizer/`: tokenizer training and persistence.
- `model/`: model architecture, dataset creation, training loop, and generation.
- `rag/`: chunking, embedding, vector store, retrieval, and pipeline orchestration.
- `app/`: Streamlit UI and FastAPI backend.
- `eval/`: evaluation metrics and reporting.
- `checkpoints/`: saved model artifacts and checkpoints.
- `notebooks/`: experimental notebooks and Colab-ready examples.
- `docs/`: documentation and onboarding guides.

## 🚀 Development Workflow

### Local setup

```bash
git clone https://github.com/yourusername/mutualfund-llm.git
cd mutualfund-llm
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Recommended development cycle

- Implement small, isolated components.
- Keep configuration in `config.yaml`.
- Use type hints, docstrings, and logging.
- Validate code with `black`, `flake8`, and `mypy`.

## 🧠 Training Workflow

1. Prepare raw mutual fund documents in `data/raw/`.
2. Clean and normalize text into `data/cleaned/`.
3. Train the tokenizer using `tokenizer/train_tokenizer.py`.
4. Build dataset loaders in `model/dataset.py`.
5. Train the model in `model/train.py`.
6. Save weights to `checkpoints/`.

## 📚 RAG Workflow

1. Chunk documents using `rag/chunker.py`.
2. Embed chunks with `rag/embedder.py`.
3. Store vectors in the vector database via `rag/vector_store.py`.
4. Retrieve relevant chunks with `rag/retriever.py`.
5. Orchestrate queries and generation in `rag/rag_pipeline.py`.

## 📌 Recommended Run Commands

### Create virtual environment

```bash
python -m venv venv
source venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run tokenizer training

```bash
python tokenizer/train_tokenizer.py --data_dir data/cleaned --config config.yaml
```

### Run model training

```bash
python model/train.py --config config.yaml --train_data data/cleaned --val_data data/cleaned
```

### Run RAG pipeline

```bash
python rag/rag_pipeline.py --config config.yaml
```

### Launch Streamlit app

```bash
streamlit run app/streamlit_app.py
```

### Launch FastAPI server

```bash
uvicorn app.api:app --host 0.0.0.0 --port 8001 --reload
```

## 🌐 VS Code → GitHub → Google Colab Workflow

1. Develop locally in VS Code.
2. Commit and push feature branches to GitHub.
3. Use GitHub for code review and version control.
4. Open the repo in Google Colab when T4 GPU resources are needed.
5. Run notebooks or modules on Colab using the same `config.yaml`.

## 🚧 Future Roadmap

- Fully implement BPE tokenizer training and inference.
- Complete transformer model forward pass and checkpointing.
- Add robust training, validation, and scheduler support.
- Add Chromadb and FAISS persistence.
- Implement prompt assembly and context-aware generation.
- Add Streamlit analytics and dashboard views.
- Add automated evaluation and reporting.
- Add unit tests and CI/CD integration.
