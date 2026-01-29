import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.data.dataloader import default_collate
import pandas as pd
import torch
import torch.nn as nn

from tqdm.auto import tqdm
import random
from torch import optim
from typing import List, Tuple, Callable, Dict, Any
from numpy.typing import NDArray
import logging

from word2vec_reviews.word2vec import Word2Vec
from word2vec_reviews.util import save, GPUCollate
from word2vec_reviews.corpus import Corpus
from word2vec_reviews.serialization import (
    load_corpus_from_parquet,
    load_training_data_from_npz
)
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path

logger = logging.getLogger(__name__)


def custom_collate(batch: List[Tuple[NDArray, NDArray, NDArray]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Custom collate function to handle variable-length arrays from NPZ."""
    target_words = torch.stack([torch.from_numpy(item[0].astype(np.int64)) for item in batch])
    samples = torch.stack([torch.from_numpy(item[1].astype(np.int64)) for item in batch])
    labels = torch.stack([torch.from_numpy(item[2].astype(np.float32)) for item in batch])
    return target_words, samples, labels


def train_model(
    model: Word2Vec, 
    train_data: List[Tuple[NDArray[np.int_], NDArray[np.int_], NDArray[np.int_]]], 
    loss_function: nn.Module, 
    optimizer: optim.Optimizer | None, 
    device: torch.device, 
    n_epochs: int = 2, 
    loss_period: int = 100, 
    collate_func: Callable = default_collate, 
    kwargs: Dict[str, Any] = {}
) -> Tuple[Word2Vec, List[float]]:
    loss_idx = 0
    loss_record = []
    model.train()

    model = model.to(device)
    writer = SummaryWriter()
    # TODO: Override default optimizer params
    optimizer = optim.AdamW(model.parameters(), lr = 5e-3, weight_decay = 1e-3)
    train_data = DataLoader(train_data, batch_size=512, shuffle=True, 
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



if __name__ == '__main__':
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('train_word2vec.log'),
            logging.StreamHandler()
        ]
    )

    # TODO: Add arg parser for config, overriding default args

    random.seed(1234)
    np.random.seed(1234)
    torch.manual_seed(1234)
    suffix = '_v2'
    save_pickle = True
    torch.set_default_dtype(torch.float32) # TODO: Remind why this is necessary, probably for MPS

    # Device argument to script
    # device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    # kwargs = {'num_workers': 1, 'pin_memory': True} if device == "cuda:0" else {}
    # num_workers does not work with MPS (well, the multiprocessing overhead is prohibitive on mps)
    kwargs = {'num_workers': 1, 'pin_memory': True} if device.type == "mps" else {}

    # Keep: For reference if using non-cpu

    collate_func = custom_collate
    logger.info(f"Running on device: {device}")

    corpus = load_corpus_from_parquet(Path(f'corpus{suffix}.parquet'))
    logger.info(f"Loaded corpus with {len(corpus.word_to_index)} unique tokens")
    
    train_data = load_training_data_from_npz(Path(f'training_data{suffix}.npz'))
    logger.info(f"Loaded {len(train_data)} training instances")


    model = Word2Vec(len(corpus.word_to_index), 50)
    logger.info(f"Created Word2Vec model with vocab size {len(corpus.word_to_index)} and embedding size 50")
    model, loss_record = train_model(model, train_data, loss_function = nn.BCELoss(), optimizer = None, device = device, n_epochs=2, loss_period=100, collate_func=collate_func, kwargs=kwargs)

    logger.info("Training complete. Saving model...")

    save(model, corpus, 'word2vec_model' + suffix, device)
    logger.info(f"Model saved to word2vec_model{suffix}")