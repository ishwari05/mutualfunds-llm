"""
Dataset utilities for Mutual Fund LLM training.

This module provides PyTorch datasets and data loading functionality.
"""

import logging
import os
from pathlib import Path
from typing import List, Optional, Tuple, Dict
import torch
from torch.utils.data import Dataset, DataLoader as TorchDataLoader
import yaml

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class TextDataset(Dataset):
    """
    PyTorch Dataset for text sequences.
    
    Loads pre-chunked text sequences and converts them to token IDs.
    
    Attributes:
        sequences (List[str]): List of text sequences
        vocab (Dict[str, int]): Token vocabulary mapping
        max_length (int): Maximum sequence length
    
    TODO: Complete implementation
    - Load sequences from files
    - Tokenization
    - Padding and truncation
    """
    
    def __init__(
        self,
        data_dir: str,
        vocab: Dict[str, int],
        max_length: int = 2048,
        preprocessing_fn=None,
    ):
        """
        Initialize text dataset.
        
        Args:
            data_dir (str): Directory containing text files
            vocab (Dict[str, int]): Vocabulary mapping
            max_length (int): Maximum sequence length
            preprocessing_fn: Optional preprocessing function
        
        Raises:
            ValueError: If data_dir doesn't exist or contains no files
        """
        self.data_dir = Path(data_dir)
        self.vocab = vocab
        self.max_length = max_length
        self.preprocessing_fn = preprocessing_fn
        
        if not self.data_dir.exists():
            raise ValueError(f"Data directory not found: {data_dir}")
        
        # Load sequences from files
        self.sequences = self._load_sequences()
        
        if not self.sequences:
            raise ValueError(f"No text files found in {data_dir}")
        
        logger.info(f"Loaded {len(self.sequences)} sequences from {data_dir}")
    
    def _load_sequences(self) -> List[str]:
        """
        Load text sequences from directory.
        
        TODO: Implement sequence loading
        - Read all .txt files
        - Optional preprocessing
        - Split into sequences if needed
        
        Returns:
            List[str]: List of text sequences
        """
        sequences = []
        txt_files = list(self.data_dir.glob('*.txt'))
        
        logger.info(f"Found {len(txt_files)} text files")
        
        for file_path in txt_files:
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    text = f.read()
                    
                    if self.preprocessing_fn:
                        text = self.preprocessing_fn(text)
                    
                    sequences.append(text)
            except Exception as e:
                logger.warning(f"Error loading {file_path}: {e}")
        
        return sequences
    
    def __len__(self) -> int:
        """Get dataset size."""
        return len(self.sequences)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a data sample.
        
        TODO: Complete implementation
        - Tokenize sequence
        - Pad/truncate to max_length
        - Create attention mask
        - Create labels (for language modeling)
        
        Args:
            idx (int): Sample index
        
        Returns:
            Dict[str, torch.Tensor]: Dictionary containing:
                - input_ids: Token IDs
                - attention_mask: Attention mask
                - labels: Labels for loss computation
        """
        sequence = self.sequences[idx]
        
        # TODO: Implement tokenization
        # For now, return placeholder tensors
        input_ids = torch.zeros(self.max_length, dtype=torch.long)
        attention_mask = torch.zeros(self.max_length, dtype=torch.long)
        labels = torch.zeros(self.max_length, dtype=torch.long)
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """
    Collate batch of samples.
    
    TODO: Implement batch collation
    - Stack tensors
    - Handle variable lengths (if needed)
    
    Args:
        batch (List[Dict]): List of samples
    
    Returns:
        Dict[str, torch.Tensor]: Batched tensors
    """
    keys = batch[0].keys()
    collated = {}
    
    for key in keys:
        tensors = [sample[key] for sample in batch]
        collated[key] = torch.stack(tensors)
    
    return collated


def create_data_loaders(
    config: Dict,
    train_data_dir: str,
    val_data_dir: Optional[str] = None,
    vocab: Optional[Dict[str, int]] = None,
) -> Tuple[TorchDataLoader, Optional[TorchDataLoader]]:
    """
    Create training and validation data loaders.
    
    Args:
        config (Dict): Configuration dictionary with training settings
        train_data_dir (str): Path to training data directory
        val_data_dir (Optional[str]): Path to validation data directory
        vocab (Optional[Dict[str, int]]): Vocabulary mapping
    
    Returns:
        Tuple[TorchDataLoader, Optional[TorchDataLoader]]: Train and validation loaders
    
    Raises:
        ValueError: If data directories don't exist
    """
    training_config = config.get('training', {})
    rag_config = config.get('rag', {})
    
    # TODO: Load vocabulary if not provided
    if vocab is None:
        vocab = {}
    
    # Create training dataset
    train_dataset = TextDataset(
        data_dir=train_data_dir,
        vocab=vocab,
        max_length=rag_config.get('chunk_size', 2048),
    )
    
    train_loader = TorchDataLoader(
        train_dataset,
        batch_size=training_config.get('batch_size', 32),
        shuffle=True,
        num_workers=training_config.get('num_workers', 4),
        pin_memory=training_config.get('pin_memory', True),
        collate_fn=collate_fn,
    )
    
    # Create validation dataset if provided
    val_loader = None
    if val_data_dir:
        val_dataset = TextDataset(
            data_dir=val_data_dir,
            vocab=vocab,
            max_length=rag_config.get('chunk_size', 2048),
        )
        
        val_loader = TorchDataLoader(
            val_dataset,
            batch_size=training_config.get('eval_batch_size', 64),
            shuffle=False,
            num_workers=training_config.get('num_workers', 4),
            pin_memory=training_config.get('pin_memory', True),
            collate_fn=collate_fn,
        )
    
    logger.info(f"Created data loaders: train_size={len(train_dataset)}")
    if val_loader:
        logger.info(f"Validation loader size: {len(val_dataset)}")
    
    return train_loader, val_loader


def preprocess_data(
    raw_data_dir: str,
    output_dir: str,
    min_length: int = 50,
) -> None:
    """
    Preprocess raw text data.
    
    TODO: Implement preprocessing
    - Clean text (remove extra whitespace, special characters)
    - Filter by length
    - Normalize encoding
    - Save preprocessed data
    
    Args:
        raw_data_dir (str): Directory with raw text files
        output_dir (str): Directory to save preprocessed data
        min_length (int): Minimum sequence length to keep
    """
    logger.info(f"Preprocessing data from {raw_data_dir} to {output_dir}")
    
    # TODO: Implement preprocessing pipeline
    os.makedirs(output_dir, exist_ok=True)
    
    logger.info("Preprocessing completed")
