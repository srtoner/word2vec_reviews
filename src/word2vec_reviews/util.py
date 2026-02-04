from tqdm import tqdm, trange
import torch
from scipy.spatial.distance import cosine
from gensim.models import KeyedVectors
from torch.utils.data.dataloader import default_collate
from typing import List, Dict, Any, Tuple
import logging

logger = logging.getLogger(__name__)

class GPUCollate:
    def __init__(self, device: torch.device) -> None:
        self.device: torch.device = device

    def __call__(self, batch: List[Any]) -> Tuple[torch.Tensor, ...]:
        return tuple(x.to(self.device) for x in default_collate(batch))
    
def get_device(use_gpu: bool = True) -> torch.device:
    '''
    Returns the appropriate torch device based on whether a GPU is available
    and the user's preference.
    '''
    if use_gpu and torch.cuda.is_available():
        return torch.device('cuda')
    elif use_gpu and torch.backends.mps.is_available():
        return torch.device('mps')
    else:
        return torch.device('cpu')
    
def get_kwargs(device: torch.device) -> Dict[str, Any]:
    '''
    Returns the appropriate kwargs for DataLoader based on the device type.
    '''
    if device.type == 'cuda':
        return {'num_workers': 1, 'pin_memory': True}
    elif device.type == 'mps':
        return {'num_workers': 0}
    else:
        return {}

def get_neighbors(model: torch.nn.Module, word_to_index: Dict[str, int], target_word: str) -> List[Dict[str, Any]]:
    """ 
    Finds the top 10 most similar words to a target word
    """
    outputs: List[Dict[str, Any]] = []
    for word, index in tqdm(word_to_index.items(), total=len(word_to_index)):
        similarity = compute_cosine_similarity(model, word_to_index, target_word, word, device=model.target_embeddings.weight.device)
        result = {"word": word, "score": similarity}
        outputs.append(result)

    # Sort by highest scores
    neighbors = sorted(outputs, key=lambda o: o['score'], reverse=True)
    return neighbors[1:11]

def compute_cosine_similarity(
    model: torch.nn.Module, 
    word_to_index: Dict[str, int], 
    word_one: str, 
    word_two: str, 
    device: torch.device
) -> float:
    '''
    Computes the cosine similarity between the two words
    '''
    try:
        word_one_index = word_to_index[word_one]
        word_two_index = word_to_index[word_two]
    except KeyError:
        return 0

    w1_idx = torch.LongTensor([word_one_index]).to(device)
    w2_idx = torch.LongTensor([word_two_index]).to(device)
    embedding_one = model.target_embeddings(w1_idx)
    embedding_two = model.target_embeddings(w2_idx)
    similarity = 1 - abs(float(cosine(embedding_one.cpu().detach().squeeze().numpy(),
                                      embedding_two.cpu().detach().squeeze().numpy())))
    return similarity



def save(model: torch.nn.Module, corpus: Any, filename: str, device: torch.device) -> None:
    '''
    Saves the model as gensim KeyedVectors with words in frequency order.
    '''
    kv = KeyedVectors(vector_size=model.embedding_size)
    
    # Build list sorted by corpus frequency order (already in index order)
    words = []
    vectors = []
    
    for index in trange(model.target_embeddings.num_embeddings, desc="Saving embeddings"):
        word = corpus.index_to_word[index]
        vector = model.target_embeddings(torch.LongTensor([index]).to(device)).cpu().detach().numpy()[0]
        words.append(word)
        vectors.append(vector)
    
    kv.add_vectors(words, vectors)
    kv.save_word2vec_format(filename, binary=False)
    logger.info(f"Saved {len(words)} word vectors to {filename}")