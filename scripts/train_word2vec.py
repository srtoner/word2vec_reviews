import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.data.dataloader import default_collate
import pickle as pkl
import torch
import torch.nn as nn

from tqdm.auto import tqdm
import random
from torch import optim

from word2vec_reviews.word2vec import Word2Vec
from word2vec_reviews.util import save, GPUCollate


from torch.utils.tensorboard import SummaryWriter

def train_model(model, train_data, loss_function, optimizer, device, n_epochs=2, loss_period=100, collate_func=default_collate, kwargs={}):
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

    for epoch in tqdm(range(n_epochs)):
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

                loss_sum = 0
                loss_idx += 1

    model.eval()
    return model, loss_record



if __name__ == '__main__':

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

    collate_func = default_collate
    print("Running on: " + str(device))

    with open('corpus' + suffix + '.pkl', 'rb') as f:
        corpus = pkl.load(f)
    
    with open('training_data' + suffix + '.pkl', 'rb') as f:
        train_data = pkl.load(f)


    model = Word2Vec(len(corpus.word_to_index), 50)
    model, loss_record = train_model(model, train_data, loss_function = nn.BCELoss(), optimizer = None, device = device, n_epochs=2, loss_period=100, collate_func=collate_func, kwargs=kwargs)

    print("Training complete.")

    save(model, corpus, 'word2vec_model' + suffix, device)