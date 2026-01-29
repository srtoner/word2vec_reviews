import numpy as np
import torch

import torch
from collections import Counter
import random
from typing import List, Dict
from numpy.typing import NDArray
import logging

# Sort of smart tokenization
from nltk.tokenize import RegexpTokenizer

# We'll use this to save our models

logger = logging.getLogger(__name__)

random.seed(1234)
np.random.seed(1234)
torch.manual_seed(1234)
suffix = 'large'

torch.set_default_dtype(torch.float32)

# device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
kwargs = {'num_workers': 1, 'pin_memory': True} if device == "cuda:0" else {}

class Corpus:

    def __init__(self) -> None:

        self.tokenizer: RegexpTokenizer = RegexpTokenizer(r'\w+')

        self.prob_table: Dict[int, float] = {}
        
        # These state variables become populated with function calls
        #
        # 1. load_data()
        # 2. generate_negative_sampling_table()

        self.word_to_index: Dict[str, int] = {} # word to unique-id
        self.index_to_word: Dict[int, str] = {} # unique-id to word

        # How many times each word occurs in our data after filtering
        self.word_counts: Counter[str] = Counter()

        # A utility data structure that lets us quickly sample "negative"
        # instances in a context. This table contains unique-ids
        self.negative_sampling_table: NDArray[np.int_] = np.array([], dtype=int)
        
        # The dataset we'll use for training, as a sequence of unique word ids
        self.full_token_sequence_as_ids: List[int] | None = None
        self.unknown_token: str = '<UNK>'
        
    def tokenize(self, text: str) -> List[str]:
        '''
        Tokenize the document and returns a list of the tokens
        '''
        return self.tokenizer.tokenize(text)        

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

        _V = Counter([t.lower() for t in tokens])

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

        # Create the mappings from word to unique integer ID and the reverse mapping.
        self.word_to_index = {word:idx for idx, word in enumerate(self.word_counts.keys())}
        self.index_to_word = {idx:word for word, idx in self.word_to_index.items()}
        self.index_to_word[-1] = self.unknown_token
        
        # Compute the probability of keeping any token of a word in subsampling. 
        # Subsampling avoids having the training data be filled with many overly common words
        # as positive examples in the context

        _N = sum([val for val in self.word_counts.values()])
        for word, idx in self.word_to_index.items():
            self.prob_table[idx] = (np.sqrt(self.word_counts[word]/(_N *0.001)) + 1) * \
                                   (_N *0.001) / max(self.word_counts[word], 1)
                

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
        table and returns this list of IDs as a numpy array. As a performance
        improvement, avoid sampling a negative example that has the same ID as
        the current positive context word.
        '''

        results: List[int] = []
        i = 0

        while i < num_samples:
            neg_sample = np.random.choice(self.negative_sampling_table)
            if neg_sample != cur_context_word_id:
                i += 1
                results.append(neg_sample)

        return results  
    
    def generate_negative_sampling_table(self, exp_power: float = 0.75, table_size: float = 1e6) -> None:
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

