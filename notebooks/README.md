# Notebooks Directory

This directory contains Jupyter notebooks for exploration, analysis, and training on Google Colab.

## Available Notebooks

### Development Notebooks (Local)

- `01_data_exploration.ipynb` - Explore and analyze mutual fund data
- `02_tokenizer_analysis.ipynb` - Analyze BPE tokenizer performance
- `03_rag_testing.ipynb` - Test RAG pipeline components

### Training Notebooks (Google Colab)

- `colab_training.ipynb` - End-to-end training workflow on Colab with T4 GPU
- `colab_inference.ipynb` - Model inference and generation examples

## How to Use

### Local Notebooks

```bash
# Start Jupyter Lab
jupyter lab

# Start Jupyter Notebook
jupyter notebook
```

### Colab Notebooks

1. Open notebook in Google Colab
2. Mount Google Drive: `from google.colab import drive; drive.mount('/content/drive')`
3. Upload project and install dependencies
4. Run cells sequentially

## Creating New Notebooks

1. Keep exploratory code in notebooks
2. Move production code to modules in respective directories
3. Document findings and conclusions
4. Clear cell outputs before committing

## Best Practices

- Use descriptive section headers
- Add markdown cells explaining logic
- Include visualizations
- Document assumptions and findings
- Save important plots and results
