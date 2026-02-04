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
import argparse
import gc

import logging

logger = logging.getLogger(__name__)

def construct_corpus(data_path: str, suffix: str = '', min_token_freq: int = 2) -> Corpus:
    """Construct a Corpus object from text data located at data_path."""
    corpus_file = Path(f'corpus{suffix}.parquet')
    
    if not corpus_file.exists():
        corpus = Corpus()
        corpus.load_data(data_path, min_token_freq=min_token_freq)
        corpus.generate_negative_sampling_table()
    else:
        corpus = load_corpus_from_parquet(corpus_file)
    
    return corpus


def construct_skipgram_training_data_batched(
    corpus: Corpus,
    output_prefix: str,
    window_size: int = 2,
    num_negative_samples: int = 2,
    batch_size: int = 50_000
) -> List[Path]:
    """Construct training data in batches, saving each batch to disk immediately.
    
    Returns list of batch file paths for later loading during training.
    """
    max_context = 2 * window_size
    current_batch: List[Tuple[NDArray[np.int_], NDArray[np.int_], NDArray[np.int_]]] = []
    input_seq = corpus.full_token_sequence_as_ids
    batch_files: List[Path] = []
    batch_num = 0
    
    logger.info(f'Building training data in batches of {batch_size:,}')
    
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

        current_batch.append((
            np.array(target_word, dtype=np.int32),
            np.array(samples, dtype=np.int32),
            np.array(labels, dtype=np.int32)
        ))

        # Save batch when full
        if len(current_batch) >= batch_size:
            batch_file = Path(f'{output_prefix}_batch_{batch_num:04d}.npz')
            save_training_data_to_npz(current_batch, batch_file)
            batch_files.append(batch_file)
            logger.info(f'Saved batch {batch_num} ({len(current_batch):,} examples) to {batch_file}')
            
            # Free memory
            del current_batch
            gc.collect()
            current_batch = []
            batch_num += 1
    
    # Save final partial batch
    if current_batch:
        batch_file = Path(f'{output_prefix}_batch_{batch_num:04d}.npz')
        save_training_data_to_npz(current_batch, batch_file)
        batch_files.append(batch_file)
        logger.info(f'Saved final batch {batch_num} ({len(current_batch):,} examples) to {batch_file}')
        del current_batch
        gc.collect()
    
    logger.info(f'Generated {len(batch_files)} batch files')
    return batch_files

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Construct Word2Vec corpus and training data from text file'
    )
    parser.add_argument(
        '--data-path',
        type=str,
        default='data/reviews-word2vec.tiny.txt',
        help='Path to input text file (default: data/reviews-word2vec.tiny.txt)'
    )
    parser.add_argument(
        '--suffix',
        type=str,
        default='_v2',
        help='Suffix for output files (default: _v2)'
    )
    parser.add_argument(
        '--min-token-freq',
        type=int,
        default=2,
        help='Minimum token frequency threshold (default: 2)'
    )
    parser.add_argument(
        '--window-size',
        type=int,
        default=2,
        help='Context window size (default: 2)'
    )
    parser.add_argument(
        '--num-negative-samples',
        type=int,
        default=2,
        help='Number of negative samples per context word (default: 2)'
    )
    parser.add_argument(
        '--force-rebuild',
        action='store_true',
        help='Force rebuild corpus even if cached version exists'
    )
    return parser.parse_args()

if __name__ == '__main__':
    args = parse_arguments()

    data_path = Path(args.data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")
    
    corpus_file = Path(f'corpus{args.suffix}.parquet')
    if args.force_rebuild and corpus_file.exists():
        corpus_file.unlink()
        logger.info(f"Removed existing corpus file: {corpus_file}")
    
    corpus = construct_corpus(str(data_path), suffix=args.suffix)
    save_corpus_to_parquet(corpus, corpus_file)
    logger.info(f"Saved corpus to {corpus_file}")
    logger.info(f"  Vocabulary size: {len(corpus.word_to_index)}")
    logger.info(f"  Token count: {len(corpus.full_token_sequence_as_ids)}")
    
    batch_prefix = f'training_data{args.suffix}'
    batch_files = construct_skipgram_training_data_batched(
        corpus,
        output_prefix=batch_prefix,
        window_size=args.window_size,
        num_negative_samples=args.num_negative_samples,
        batch_size=50_000 
    )
    
    logger.info(f"\nSaved {len(batch_files)} training data batches:")
    total_examples = 0
    for batch_file in batch_files:
        batch_data = np.load(batch_file, allow_pickle=True)
        batch_size = len(batch_data['target_words'])
        total_examples += batch_size
        logger.info(f"  {batch_file.name}: {batch_size:,} examples")
    logger.info(f"  Total training instances: {total_examples:,}")
    
    batch_list_file = Path(f'{batch_prefix}_batches.txt')
    with open(batch_list_file, 'w') as f:
        for batch_file in batch_files:
            f.write(f"{batch_file}\n")
    logger.info(f"\nBatch list saved to: {batch_list_file}")
    logger.info("Use this file with train_word2vec.py --batch-list flag")