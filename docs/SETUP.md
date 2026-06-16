# Setup and Deployment Guide

## Table of Contents

1. [Local Development Setup](#local-development-setup)
2. [Google Colab Setup](#google-colab-setup)
3. [Quick Start Commands](#quick-start-commands)
4. [Training on Colab](#training-on-colab)
5. [Deployment](#deployment)
6. [Troubleshooting](#troubleshooting)

---

## Local Development Setup

### Prerequisites

- Python 3.9 or higher
- pip or conda
- Git
- VS Code (recommended)
- 8GB RAM minimum
- CUDA-capable GPU (optional, for local inference)

### Step 1: Clone Repository

```bash
# Clone the repository
git clone https://github.com/yourusername/mutualfund-llm.git
cd mutualfund-llm
```

### Step 2: Create Virtual Environment

#### Using venv (recommended)

```bash
# Create virtual environment
python -m venv venv

# Activate (macOS/Linux)
source venv/bin/activate

# Activate (Windows)
venv\Scripts\activate
```

#### Using conda

```bash
# Create conda environment
conda create -n mutualfund-llm python=3.10

# Activate
conda activate mutualfund-llm
```

### Step 3: Install Dependencies

```bash
# Upgrade pip
pip install --upgrade pip setuptools wheel

# Install requirements
pip install -r requirements.txt

# Install development dependencies (optional)
pip install -e ".[dev]"
```

### Step 4: Verify Installation

```bash
# Check Python version
python --version

# Check PyTorch installation
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"

# Check other dependencies
python -c "import numpy, pandas, streamlit, fastapi; print('All imports successful')"
```

---

## Google Colab Setup

### Step 1: Prepare on Local Machine

```bash
# Create a compressed archive
cd ..
tar -czf mutualfund-llm.tar.gz mutualfund-llm/

# Upload to Google Drive
# 1. Go to Google Drive
# 2. Upload mutualfund-llm.tar.gz
```

### Step 2: Create Colab Notebook

```python
# In a new Google Colab cell:

# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# Extract project
!cd /content && tar -xzf /content/drive/MyDrive/mutualfund-llm.tar.gz

# Change to project directory
%cd /content/mutualfund-llm

# Install dependencies
!pip install -q -r requirements.txt

# Verify GPU
!nvidia-smi
```

### Step 3: Configure Colab Runtime

1. Go to Runtime → Change runtime type
2. Select GPU → T4
3. Click Save

---

## Quick Start Commands

### Tokenizer Training

```bash
# Train BPE tokenizer
python tokenizer/train_tokenizer.py \
    --data_dir data/cleaned \
    --vocab_size 50000 \
    --output tokenizer/bpe_tokenizer.json

# Alternative: Using config
python tokenizer/train_tokenizer.py --config config.yaml
```

### Model Training (Local CPU)

```bash
# Training on CPU (slow, for testing)
python model/train.py \
    --config config.yaml \
    --train_data data/chunks \
    --output_dir checkpoints/model_checkpoint
```

### Model Training (Colab GPU)

```bash
# In Colab:
!python model/train.py \
    --config config.yaml \
    --train_data data/chunks \
    --output_dir checkpoints/model_checkpoint
```

### Streamlit UI

```bash
# Launch Streamlit app
streamlit run app/streamlit_app.py

# With custom config
streamlit run app/streamlit_app.py -- --config custom_config.yaml

# Access at: http://localhost:8501
```

### FastAPI Server

```bash
# Start FastAPI server
uvicorn app.api:app --host 0.0.0.0 --port 8001 --reload

# Access Swagger docs at: http://localhost:8001/docs
```

### Data Processing

```bash
# Download data
python scripts/download_data.py \
    --output data/raw \
    --source sec

# Preprocess data
python -c "
from model.dataset import preprocess_data
preprocess_data('data/raw', 'data/cleaned')
"

# Chunk documents
python -c "
from rag.chunker import SemanticChunker
import yaml
config = yaml.safe_load(open('config.yaml'))
chunker = SemanticChunker(config['rag'])
chunks = chunker.process_documents('data/cleaned')
print(f'Created {len(chunks)} chunks')
"
```

### Evaluation

```bash
# Evaluate model
python eval/evaluate.py \
    --model_path checkpoints/model_checkpoint \
    --test_data data/test \
    --output eval_report.txt
```

---

## Training on Colab

### Complete Training Workflow

```python
# Cell 1: Setup
from google.colab import drive
drive.mount('/content/drive')
!cd /content && tar -xzf /content/drive/MyDrive/mutualfund-llm.tar.gz
%cd /content/mutualfund-llm
!pip install -q -r requirements.txt

# Cell 2: Download Data
!python scripts/download_data.py --output data/raw --source sec

# Cell 3: Preprocess
!python -c "from model.dataset import preprocess_data; preprocess_data('data/raw', 'data/cleaned')"

# Cell 4: Train Tokenizer
!python tokenizer/train_tokenizer.py --config config.yaml

# Cell 5: Chunk Documents
!python -c "
from rag.chunker import SemanticChunker
import yaml
config = yaml.safe_load(open('config.yaml'))
chunker = SemanticChunker(config['rag'])
chunks = chunker.process_documents('data/cleaned')
"

# Cell 6: Train Model (will take several hours)
!python model/train.py --config config.yaml --train_data data/chunks

# Cell 7: Save to Drive
!cp -r checkpoints/model_checkpoint /content/drive/MyDrive/
!cp -r tokenizer/bpe_tokenizer.json /content/drive/MyDrive/
```

### Monitoring Training

```python
# Monitor GPU usage
!nvidia-smi

# Check training progress
import os
checkpoints = os.listdir('checkpoints/model_checkpoint')
print(f"Saved checkpoints: {len(checkpoints)}")
```

---

## Deployment

### Docker Deployment

```dockerfile
# Dockerfile
FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

# For Streamlit
EXPOSE 8501
CMD ["streamlit", "run", "app/streamlit_app.py"]

# For FastAPI
# EXPOSE 8001
# CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8001"]
```

Build and run:

```bash
# Build
docker build -t mutualfund-llm .

# Run Streamlit
docker run -p 8501:8501 mutualfund-llm

# Run FastAPI
# docker run -p 8001:8001 mutualfund-llm
```

### Production Deployment

```bash
# Using gunicorn for FastAPI
pip install gunicorn

gunicorn -w 4 -b 0.0.0.0:8001 app.api:app

# Using Streamlit Cloud (recommended for Streamlit)
# Push to GitHub → Connect to Streamlit Cloud
```

---

## Troubleshooting

### Issue: Out of Memory

```bash
# Reduce batch size
# Edit config.yaml:
training:
  batch_size: 16  # Reduce from 32

# Reduce model size
model:
  hidden_size: 512  # Reduce from 768
  num_hidden_layers: 6  # Reduce from 12
```

### Issue: CUDA Out of Memory

```bash
# On Colab:
import torch
torch.cuda.empty_cache()

# Or restart runtime: Runtime → Restart runtime
```

### Issue: Module Import Errors

```bash
# Ensure project is in PYTHONPATH
import sys
sys.path.insert(0, '/content/mutualfund-llm')

# Or on local machine:
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
```

### Issue: FileNotFoundError

```bash
# Always check file paths are absolute or relative to correct directory
import os
os.chdir('/content/mutualfund-llm')  # Colab
os.getcwd()  # Verify current directory
```

### Issue: Slow Training

```bash
# Check GPU is being used
import torch
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))

# Reduce logging frequency
training:
  log_steps: 500  # Increase from 100
```

---

## Environment Variables

Create `.env` file:

```bash
# Project paths
PROJECT_ROOT=/path/to/mutualfund-llm
DATA_DIR=${PROJECT_ROOT}/data
CHECKPOINT_DIR=${PROJECT_ROOT}/checkpoints

# Model settings
MODEL_NAME=mutual-fund-llm
CUDA_VISIBLE_DEVICES=0

# API settings
API_HOST=0.0.0.0
API_PORT=8001
API_DEBUG=true
```

Load in Python:

```python
import os
from dotenv import load_dotenv

load_dotenv()
project_root = os.getenv('PROJECT_ROOT')
data_dir = os.getenv('DATA_DIR')
```

---

## Development Workflow Best Practices

### 1. Use Version Control

```bash
# Create feature branch
git checkout -b feature/new-component

# Make changes
git add .
git commit -m "feat: add new component"

# Push and create PR
git push origin feature/new-component
```

### 2. Code Style

```bash
# Format code
black .

# Check style
flake8 .

# Type checking
mypy .
```

### 3. Testing

```bash
# Run tests
pytest tests/

# With coverage
pytest --cov=. tests/
```

### 4. Logging

```python
import logging

logger = logging.getLogger(__name__)

logger.debug("Debug message")
logger.info("Info message")
logger.warning("Warning message")
logger.error("Error message")
```

---

## Next Steps

1. **Download Data**: Use `scripts/download_data.py`
2. **Train Tokenizer**: Use `tokenizer/train_tokenizer.py`
3. **Preprocess**: Clean and chunk data
4. **Train Model**: Use `model/train.py` on Colab
5. **Build RAG**: Index documents in vector store
6. **Launch UI**: Use `streamlit run app/streamlit_app.py`
7. **Deploy**: Use Docker or cloud platform

---

## Support

- Issues: GitHub Issues
- Documentation: See `docs/` folder
- Questions: GitHub Discussions
- Email: your.email@example.com

---

**Last Updated**: 2024-06-09
