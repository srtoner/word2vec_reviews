from word2vec_reviews.corpus import Corpus
import os
import pickle
import numpy as np
from tqdm import tqdm
from typing import List, Tuple
from numpy.typing import NDArray


def construct_corpus(data_path: str, suffix: str = '') -> Corpus:
    """Construct a Corpus object from text data located at data_path."""
    corpus = Corpus()
    
    # TODO: Fix this to use parquet files instead of pickle
    if not os.path.exists('corpus' + suffix + '.pkl'):
        corpus.load_data(data_path, min_token_freq=2)
        corpus.generate_negative_sampling_table()
    else:
        with open('corpus' + suffix + '.pkl', 'rb') as f:
            corpus = pickle.load(f)
    
    return corpus


def construct_skipgram_training_data(
    corpus: Corpus, 
    training_data: List[Tuple[NDArray[np.int_], NDArray[np.int_], NDArray[np.int_]]] | None = None, 
    suffix: str = ''
) -> List[Tuple[NDArray[np.int_], NDArray[np.int_], NDArray[np.int_]]]:
    """Construct a skipgram model training dataset from a Corpus object."""

    window_size = 2
    num_negative_samples_per_target = 2
    max_context = 2 * window_size
    
    training_data = training_data if training_data is not None else []
    # input_seq = []
    input_seq = corpus.full_token_sequence_as_ids

    # TODO: Have this be an argument

    # TODO: This is probably due to having the training data crash midway through
    # if not os.path.exists('training_data' + suffix + '.pkl'):
    #     input_seq = corpus.full_token_sequence_as_ids
    # else:
    #     with open('training_data' + suffix + '.pkl', 'rb') as f:
    #         training_data = pickle.load(f)
        
        
    # Loop through each token in the corpus and generate an instance for each, 
    # adding it to training_data
    # for _ in []:
    for i in tqdm(range(len(input_seq))):

        # For exach target word in our dataset, select context words 
        # within +/- the window size in the token sequence
        target_word = [input_seq[i]]
        # Skip over training instances that are <UNK>
        if corpus.index_to_word[input_seq[i]] == corpus.unknown_token:
            continue

        tail, head = max(i - window_size, 0), min(len(input_seq) - i, window_size)

        context = input_seq[tail:i] + input_seq[(i + 1):(head + i + 1)]
        # Remove subsampled words
        context = [c for c in context if c != -1]

        n_context = len(context)
        if not n_context:
            context = target_word
            n_context = 1

        # Determine how many context words are missing
        deficit = max_context - n_context

        samples = [c for c in context]
        labels = [1.0] * n_context

        # make up the deficit of positive samples with negative samples from the context
        if deficit:
            samples += corpus.generate_negative_samples(np.random.choice(samples), deficit)
            labels += [0.0] * deficit

        # For each positive target, we need to select negative examples of
        # words that were not in the context. Use the num_negative_samples_per_target
        # hyperparameter to generate these, using the generate_negative_samples()
        # method from the Corpus class

        for c in range(max_context):
            samples += corpus.generate_negative_samples(samples[c], num_negative_samples_per_target)
            labels += [0.0] * num_negative_samples_per_target

        training_data.append(
                                (
                                    np.array(target_word, dtype=int),
                                    np.array(samples, dtype=int),
                                    np.array(labels, dtype=int)
                                )
        )
    # TODO: Have this return training data / corpus as on object

    return training_data



    


if __name__ == '__main__':

    data_path = 'data/reviews-word2vec.tiny.txt'
    suffix = '_v2'

    corpus = construct_corpus(data_path, suffix=suffix)


    with open('corpus' + suffix + '.pkl', 'wb') as f:
        pickle.dump(corpus, f)
    print("Constructed and saved corpus object")
    
    training_data = construct_skipgram_training_data(corpus, suffix=suffix)
    print("Constructed training data")

    # TODO: Move away from pickle to parquet

    with open('training_data' + suffix + '.pkl', 'wb') as f:
        pickle.dump(training_data, f)

    print(f"Saved training data to training_data{suffix}.pkl")