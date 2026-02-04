import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.dataloader import default_collate
import pandas as pd
import torch
import torch.nn as nn
import gc

from tqdm.auto import tqdm
import random
from torch import optim
from typing import List, Tuple, Callable, Dict, Any
from numpy.typing import NDArray
import logging
import argparse

from word2vec_reviews.word2vec import Word2Vec
from word2vec_reviews.util import save, get_device, get_kwargs
from word2vec_reviews.serialization import (
    load_corpus_from_parquet,
    load_training_data_from_npz
)
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path

logger = logging.getLogger(__name__)


class MultiFileBatchDataset(Dataset):
    """Dataset that loads training data from multiple batch files on-demand."""
    
    def __init__(self, batch_files: List[Path]):
        self.batch_files = batch_files
        self.cumulative_sizes = []
        self.total_size = 0
        
        # Calculate cumulative sizes without loading data
        logger.info("Scanning batch files...")
        for batch_file in batch_files:
            data = np.load(batch_file, allow_pickle=True)
            batch_size = len(data['target_words'])
            self.total_size += batch_size
            self.cumulative_sizes.append(self.total_size)
        
        logger.info(f"Total examples across {len(batch_files)} batches: {self.total_size:,}")
        self._current_batch_idx = -1
        self._current_batch_data = None
    
    def __len__(self) -> int:
        return self.total_size
    
    def _load_batch(self, batch_idx: int) -> List[Tuple[NDArray, NDArray, NDArray]]:
        """Load a specific batch file."""
        if self._current_batch_idx != batch_idx:
            # Free previous batch
            if self._current_batch_data is not None:
                del self._current_batch_data
                gc.collect()
            
            # Load new batch
            from word2vec_reviews.serialization import load_training_data_from_npz
            self._current_batch_data = load_training_data_from_npz(self.batch_files[batch_idx])
            self._current_batch_idx = batch_idx
        
        return self._current_batch_data
    
    def __getitem__(self, idx: int) -> Tuple[NDArray, NDArray, NDArray]:
        # Find which batch file contains this index
        batch_idx = 0
        for i, cumsum in enumerate(self.cumulative_sizes):
            if idx < cumsum:
                batch_idx = i
                break
        

        local_idx = idx if batch_idx == 0 else idx - self.cumulative_sizes[batch_idx - 1]
        
        batch_data = self._load_batch(batch_idx)
        return batch_data[local_idx]


def custom_collate(batch: List[Tuple[NDArray, NDArray, NDArray]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Custom collate function - converts numpy to torch"""
    target_words = torch.from_numpy(np.stack([item[0] for item in batch]))
    samples = torch.from_numpy(np.stack([item[1] for item in batch]))
    labels = torch.from_numpy(np.stack([item[2] for item in batch]))
    return target_words, samples, labels


def train_model(
    model: Word2Vec, 
    train_data: List[Tuple[NDArray[np.int_], NDArray[np.int_], NDArray[np.int_]]], 
    loss_function: nn.Module, 
    optimizer: optim.Optimizer | None, 
    device: torch.device, 
    n_epochs: int = 2,
    batch_size: int = 512,
    lr: float = 5e-3,
    weight_decay: float = 1e-3,
    loss_period: int = 100, 
    collate_func: Callable = custom_collate, 
    kwargs: Dict[str, Any] = {}
) -> Tuple[Word2Vec, List[float]]:
    loss_idx = 0
    loss_record = []
    model.train()

    model = model.to(device)
    writer = SummaryWriter()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    train_data = DataLoader(train_data, batch_size=batch_size, shuffle=True, 
                collate_fn=collate_func,
                **kwargs)

    logger.info(f"Starting training for {n_epochs} epochs")
    for epoch in tqdm(range(n_epochs)):
        logger.info(f"Epoch {epoch + 1}/{n_epochs} started")
        loss_sum = 0
    
        for step, data in tqdm(enumerate(train_data)):
            data = tuple(d.to(device) for d in data)
            model.train()
            model.zero_grad()
            target_ids, context_ids, labels = data

            output = model(target_ids, context_ids)
            loss = loss_function(output, labels.float())
            loss.backward()
            optimizer.step()

            loss_sum += loss.item()
            
            if not step % loss_period and step:
                writer.add_scalar("Loss", loss_sum, loss_idx)
                loss_record.append(loss_sum)
                logger.info(f"Step {step}, Loss: {loss_sum:.4f}")

                loss_sum = 0
                loss_idx += 1

    logger.info("Training completed successfully")
    model.eval()
    return model, loss_record

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train Word2Vec model on prepared corpus data'
    )
    parser.add_argument(
        '--suffix',
        type=str,
        default='_v2',
        help='Suffix for input/output files (default: _v2)'
    )

    parser = argparse.ArgumentParser(
        description='Train Word2Vec model on prepared corpus data'
    )
    parser.add_argument(
        '--suffix',
        type=str,
        default='_v2',
        help='Suffix for input/output files (default: _v2)'
    )
    parser.add_argument(
        '--embedding-size',
        type=int,
        default=50,
        help='Embedding dimension size (default: 50)'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=2,
        help='Number of training epochs (default: 2)'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=512,
        help='Training batch size (default: 512)'
    )
    parser.add_argument(
        '--lr',
        type=float,
        default=5e-3,
        help='Learning rate (default: 5e-3)'
    )
    parser.add_argument(
        '--weight-decay',
        type=float,
        default=1e-3,
        help='Weight decay for optimizer (default: 1e-3)'
    )
    parser.add_argument(
        '--loss-period',
        type=int,
        default=100,
        help='Log loss every N steps (default: 100)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=1234,
        help='Random seed for reproducibility (default: 1234)'
    )
    parser.add_argument(
        '--cpu',
        action='store_true',
        help='Force CPU usage even if GPU is available'
    )
    parser.add_argument(
        '--batch-list',
        type=str,
        help='Path to file containing list of batch files (one per line) for memory-efficient loading'
    )
    
    return parser.parse_args()


if __name__ == '__main__':
    
    args = parse_arguments()
    
    log_dir = Path('logs')
    log_dir.mkdir(exist_ok=True)
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_dir / 'train_word2vec.log'),
            logging.StreamHandler()
        ]
    )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_default_dtype(torch.float32)

    device = get_device(use_gpu=not args.cpu)
    kwargs = get_kwargs(device)

    collate_func = custom_collate
    logger.info(f"Running on device: {device}")
    logger.info(f"Training configuration: epochs={args.epochs}, batch_size={args.batch_size}, lr={args.lr}")

    corpus_file = Path(f'corpus{args.suffix}.parquet')
    if not corpus_file.exists():
        raise FileNotFoundError(
            f"Corpus file not found: {corpus_file}. Run construct_corpus.py first."
        )
    
    corpus = load_corpus_from_parquet(corpus_file)
    logger.info(f"Loaded corpus with {len(corpus.word_to_index)} unique tokens")
    
    # Load training data - either single file or batch list
    if args.batch_list:
        # Load from multiple batch files
        batch_list_file = Path(args.batch_list)
        if not batch_list_file.exists():
            raise FileNotFoundError(f"Batch list file not found: {batch_list_file}")
        
        with open(batch_list_file, 'r') as f:
            batch_files = [Path(line.strip()) for line in f if line.strip()]
        
        # Validate batch files exist
        missing_files = [f for f in batch_files if not f.exists()]
        if missing_files:
            raise FileNotFoundError(f"Batch files not found: {missing_files}")
        
        logger.info(f"Loading training data from {len(batch_files)} batch files")
        train_data = MultiFileBatchDataset(batch_files)
        logger.info(f"Loaded {len(train_data):,} training instances (lazy loading)")
    else:
        # All of training data fit in memory, only one file
        training_file = Path(f'training_data{args.suffix}.npz')
        if not training_file.exists():
            raise FileNotFoundError(
                f"Training data not found: {training_file}. Run construct_corpus.py first."
            )
        
        train_data = load_training_data_from_npz(training_file)
        logger.info(f"Loaded {len(train_data)} training instances")

    # Create and train model
    model = Word2Vec(len(corpus.word_to_index), args.embedding_size)
    logger.info(f"Created Word2Vec model with vocab size {len(corpus.word_to_index)} and embedding size {args.embedding_size}")
    
    model, loss_record = train_model(
        model,
        train_data,
        loss_function=nn.BCELoss(),
        optimizer=None,
        device=device,
        n_epochs=args.epochs,
        loss_period=args.loss_period,
        collate_func=collate_func,
        kwargs=kwargs
    )

    # Save model
    output_file = f'word2vec_model{args.suffix}'
    logger.info(f"Training complete. Saving model to {output_file}...")
    save(model, corpus, output_file, device)
    logger.info(f"Model saved successfully")