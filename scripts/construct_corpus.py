from word2vec_reviews.corpus import Corpus
from word2vec_reviews.serialization import (
    save_corpus_to_parquet,
    load_corpus_from_parquet,
    save_training_data_to_npz
)
import numpy as np
from tqdm import tqdm
from pathlib import Path
from typing import List, Tuple
from numpy.typing import NDArray


def construct_corpus(data_path: str, suffix: str = '') -> Corpus:
    """Construct a Corpus object from text data located at data_path."""
    corpus_file = Path(f'corpus{suffix}.parquet')
    
    if not corpus_file.exists():
        corpus = Corpus()
        corpus.load_data(data_path, min_token_freq=2)
        corpus.generate_negative_sampling_table()
    else:
        corpus = load_corpus_from_parquet(corpus_file)
    
    return corpus


def construct_skipgram_training_data(
    corpus: Corpus,
    window_size: int = 2,
    num_negative_samples: int = 2
) -> List[Tuple[NDArray[np.int_], NDArray[np.int_], NDArray[np.int_]]]:
    """Construct a skipgram model training dataset from a Corpus object."""
    max_context = 2 * window_size
    training_data: List[Tuple[NDArray[np.int_], NDArray[np.int_], NDArray[np.int_]]] = []
    input_seq = corpus.full_token_sequence_as_ids
    
    for i in tqdm(range(len(input_seq)), desc="Building training data"):
        target_word = [input_seq[i]]
        
        # Skip <UNK> tokens
        if corpus.index_to_word[input_seq[i]] == corpus.unknown_token:
            continue

        tail = max(i - window_size, 0)
        head = min(len(input_seq) - i, window_size)
        context = input_seq[tail:i] + input_seq[(i + 1):(head + i + 1)]
        context = [c for c in context if c != -1]  # Remove subsampled words

        n_context = len(context) or 1
        if not context:
            context = target_word

        deficit = max_context - n_context
        samples = context.copy()
        labels = [1.0] * n_context

        # Fill deficit with negative samples
        if deficit:
            samples.extend(corpus.generate_negative_samples(np.random.choice(samples), deficit))
            labels.extend([0.0] * deficit)

        # Add negative samples for each context word
        for sample in samples[:max_context]:
            samples.extend(corpus.generate_negative_samples(sample, num_negative_samples))
            labels.extend([0.0] * num_negative_samples)

        training_data.append((
            np.array(target_word, dtype=np.int32),
            np.array(samples, dtype=np.int32),
            np.array(labels, dtype=np.int32)
        ))
    
    return training_data


if __name__ == '__main__':
    DATA_PATH = Path('data/reviews-word2vec.tiny.txt')
    SUFFIX = '_v2'

    corpus = construct_corpus(str(DATA_PATH), suffix=SUFFIX)
    corpus_file = Path(f'corpus{SUFFIX}.parquet')
    save_corpus_to_parquet(corpus, corpus_file)
    print(f"Saved corpus to {corpus_file}")
    
    training_data = construct_skipgram_training_data(corpus)
    training_file = Path(f'training_data{SUFFIX}.npz')
    save_training_data_to_npz(training_data, training_file)
    print(f"Saved training data to {training_file}")