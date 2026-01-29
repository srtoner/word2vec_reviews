import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pathlib import Path
from typing import List, Tuple
from collections import Counter
from numpy.typing import NDArray

from word2vec_reviews.corpus import Corpus


def save_corpus_to_parquet(corpus: Corpus, filepath: str | Path) -> None:
    """Save Corpus object to parquet format with efficient serialization."""
    filepath = Path(filepath)
    
    # Create Arrow table with native types instead of JSON
    table = pa.table({
        'word_to_index': [corpus.word_to_index],  # dict stored as single row
        'index_to_word': [{str(k): v for k, v in corpus.index_to_word.items()}],
        'word_counts': [dict(corpus.word_counts)],
        'prob_table': [{str(k): v for k, v in corpus.prob_table.items()}],
        'unknown_token': [corpus.unknown_token],
        'negative_sampling_table': [corpus.negative_sampling_table],
        'full_token_sequence_as_ids': [corpus.full_token_sequence_as_ids]
    })
    
    pq.write_table(table, filepath, compression='snappy')


def load_corpus_from_parquet(filepath: str | Path) -> Corpus:
    """Load Corpus object from parquet format."""
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Corpus file not found: {filepath}")
    
    table = pq.read_table(filepath)
    df = table.to_pandas()
    
    corpus = Corpus()
    corpus.word_to_index = df['word_to_index'].iloc[0]
    corpus.index_to_word = {int(k): v for k, v in df['index_to_word'].iloc[0].items()}
    corpus.word_counts = Counter(df['word_counts'].iloc[0])
    corpus.prob_table = {int(k): v for k, v in df['prob_table'].iloc[0].items()}
    corpus.unknown_token = df['unknown_token'].iloc[0]
    corpus.negative_sampling_table = np.array(df['negative_sampling_table'].iloc[0], dtype=np.int32)
    corpus.full_token_sequence_as_ids = df['full_token_sequence_as_ids'].iloc[0]
    
    return corpus


def save_training_data_to_npz(
    training_data: List[Tuple[NDArray[np.int_], NDArray[np.int_], NDArray[np.int_]]], 
    filepath: str | Path
) -> None:
    """Save training data to NPZ format with proper dtypes for efficient loading."""
    filepath = Path(filepath).with_suffix('.npz')
    
    # Stack into 2D arrays with proper dtypes (no object dtype)
    # All instances have same shape, so we can stack efficiently
    target_words = np.stack([item[0].astype(np.int64) for item in training_data])
    samples = np.stack([item[1].astype(np.int64) for item in training_data])
    labels = np.stack([item[2].astype(np.float32) for item in training_data])
    
    np.savez_compressed(
        filepath,
        target_words=target_words,
        samples=samples,
        labels=labels
    )


def load_training_data_from_npz(
    filepath: str | Path
) -> List[Tuple[NDArray[np.int_], NDArray[np.int_], NDArray[np.int_]]]:
    """Load training data from NPZ format."""
    filepath = Path(filepath).with_suffix('.npz')
    if not filepath.exists():
        raise FileNotFoundError(f"Training data file not found: {filepath}")
    
    data = np.load(filepath)
    
    # Data is already properly typed, just convert to list of tuples
    return list(zip(
        data['target_words'],
        data['samples'],
        data['labels']
    ))
