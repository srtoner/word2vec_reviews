import torch
import torch.nn as nn

class Word2Vec(nn.Module):
    # TODO: Update comments / docstrings
    # TODO: Have this actually go to the
    # this particular implementation is for the skip-gram with negative sampling (SGNS) model
    
    def __init__(self, vocab_size: int, embedding_size: int) -> None:
        super(Word2Vec, self).__init__()

        self.vocab_size: int = vocab_size
        self.embedding_size: int = embedding_size

        self.target_embeddings: nn.Embedding = nn.Embedding(vocab_size, embedding_size)
        self.context_embeddings: nn.Embedding = nn.Embedding(vocab_size, embedding_size)
        self.init_emb(init_range=0.5/self.vocab_size)
        
    def init_emb(self, init_range: float) -> None:

        nn.init.uniform_(self.target_embeddings.weight, -init_range, init_range)
        nn.init.uniform_(self.context_embeddings.weight, -init_range, init_range)
        
    def forward(self, target_word_id: torch.Tensor, context_word_ids: torch.Tensor) -> torch.Tensor:
        ''' 
        Predicts whether each context word was actually in the context of the target word.
        The input is a tensor with a single target word's id and a tensor containing each
        of the context words' ids (this includes both positive and negative examples).
        '''

        # Embedded target word
        h = self.target_embeddings(target_word_id) # Shape: batch size, 1, embedding_dim

        # Embedded Context words
        u = self.context_embeddings(context_word_ids) # 
        u = u.transpose(1, 2)

        product = torch.bmm(h,u)
        sum = torch.sum(product, dim=1)
        sig = torch.sigmoid(sum)
        return sig

