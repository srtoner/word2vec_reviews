import numpy as np
from collections import Counter
import random
from typing import List, Dict
from numpy.typing import NDArray
import logging
from nltk.tokenize import RegexpTokenizer

logger = logging.getLogger(__name__)

# Subsampling threshold for frequent words
SUBSAMPLE_THRESHOLD = 1e-3
# Power for negative sampling distribution
NEGATIVE_SAMPLING_POWER = 0.75
# Size of negative sampling lookup table
NEGATIVE_SAMPLING_TABLE_SIZE = int(1e6)


class Corpus:

    def __init__(self) -> None:
        self.tokenizer: RegexpTokenizer = RegexpTokenizer(r'\w+')
        self.prob_table: Dict[int, float] = {}
        self.word_to_index: Dict[str, int] = {} # word to unique-id
        self.index_to_word: Dict[int, str] = {} # unique-id to word

        # How many times each word occurs in our data after filtering
        self.word_counts: Counter[str] = Counter()

        # A utility data structure that lets us quickly sample "negative"
        # instances in a context. This table contains unique-ids
        self.negative_sampling_table: NDArray[np.int_] = np.array([], dtype=int)
        self.full_token_sequence_as_ids: List[int] | None = None
        self.unknown_token: str = '<UNK>'
        
    def tokenize(self, text: str) -> List[str]:
        '''
        Tokenize the document and returns a list of the tokens
        '''
        return self.tokenizer.tokenize(text.lower())        

    def load_data(self, file_name: str, min_token_freq: int) -> None:
        '''
        Reads the data from the specified file as long long sequence of text
        (ignoring line breaks) and populates the data structures of this
        word2vec object.
        '''

        # Read in the file and create a long sequence of tokens for learning
        logger.info('Reading data and tokenizing')

        with open(file_name, 'r') as file:
            text = file.read() # ignore line breaks

        logger.info('Counting token frequencies')
        tokens = self.tokenize(text)

        _V = Counter(tokens)

        # Replace all tokens below the min_token_frequency with an <UNK>
        # token; update self.word_counts to be the number of times each word
        # occurs (including <UNK>)
        
        logger.info(f"Performing minimum thresholding with min_token_freq={min_token_freq}")

        unk_count = 0
        for key, val in _V.items():
            if val < min_token_freq:
                unk_count += val
            else:
                self.word_counts[key] = val
        
        self.word_counts[self.unknown_token] = unk_count

        # Create mappings in frequency order (most common first) for gensim compatibility
        # Sort by frequency descending, then alphabetically for ties
        sorted_words = sorted(self.word_counts.items(), key=lambda x: (-x[1], x[0]))
        self.word_to_index = {word: idx for idx, (word, _) in enumerate(sorted_words)}
        self.index_to_word = {idx: word for word, idx in self.word_to_index.items()}
        
        # Compute the probability of keeping any token of a word in subsampling. 
        # Subsampling avoids having the training data be filled with many overly common words
        # as positive examples in the context

        _N = sum([val for val in self.word_counts.values()])
        for word, idx in self.word_to_index.items():
            self.prob_table[idx] = (np.sqrt(self.word_counts[word]/(_N * SUBSAMPLE_THRESHOLD)) + 1) * \
                                   (_N * SUBSAMPLE_THRESHOLD) / max(self.word_counts[word], 1)
                

        # Process the list of tokens (after min-freq filtering) to fill
        # a new list self.full_token_sequence_as_ids where 
        #
        # Probabilistically choose whether to keep each *token* based on the
        # subsampling probabilities; convert tokens to unique ids for faster training.

        self.full_token_sequence_as_ids = [self.word_to_index[w] if w in self.word_counts 
                                                                 else self.word_to_index[self.unknown_token] 
                                                                 for w in tokens]

        subsampled_seq = []

        for t in self.full_token_sequence_as_ids:
            if self.prob_table[t] > np.random.uniform():
                subsampled_seq.append(t)

        self.full_token_sequence_as_ids = subsampled_seq

        logger.info(f'Loaded all data from {file_name}; saw {len(self.full_token_sequence_as_ids)} tokens ({len(self.word_to_index)} unique)')
    
    def generate_negative_samples(self, cur_context_word_id: int, num_samples: int) -> List[int]:
        '''
        Randomly samples the specified number of negative samples from the lookup
        table and returns this list of IDs. Excludes the current positive context word.
        '''
        # Sample extra to account for filtering, then deduplicate
        oversample_factor = 1.2
        samples = np.random.choice(
            self.negative_sampling_table,
            size=int(num_samples * oversample_factor)
        )
        
        # Filter out the positive context word
        filtered = samples[samples != cur_context_word_id]
        
        # If we don't have enough samples, sample more
        while len(filtered) < num_samples:
            additional = np.random.choice(
                self.negative_sampling_table,
                size=num_samples - len(filtered) + 5
            )
            filtered = np.concatenate([filtered, additional[additional != cur_context_word_id]])
        
        return filtered[:num_samples].tolist()  
    
    def generate_negative_sampling_table(self, exp_power: float = NEGATIVE_SAMPLING_POWER, table_size: float = NEGATIVE_SAMPLING_TABLE_SIZE) -> None:
        '''
        Generates a list data structure to randomly index into to 
        select a negative training example (i.e., a word that was *not* present in the context). 
        '''

  
        logger.info(f"Generating negative sampling table with size {int(table_size)}")
        
        _N = sum([val for val in self.word_counts.values()])
        freq = np.array([val / _N for val in self.word_counts.values()])
        power_arr = np.ones(freq.shape)
        power_arr.fill(exp_power)
        
        probs = np.power(freq, power_arr) / \
                np.sum(np.power(freq, power_arr))

        self.negative_sampling_table = np.random.choice(a=np.array([val for val in self.word_to_index.values()],dtype = int),
                                                        size = int(table_size),
                                                        p=probs
        )

