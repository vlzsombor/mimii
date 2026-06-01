from model import WaveformAutoencoder
from dataset import MIMIIDataset
from __init__ import DATA_DIR
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from DatasetType import DatasetType


def get_loss(batch, model, loss_fn):
    loss_fns = []
    for b in batch:
        b = b.unsqueeze(0)
        r = model(b)
        loss = loss_fn(r, b)
        loss_fns.append(loss.item())
    np_array = np.array(loss_fns)
    print(f"mean={np_array.mean():.6f}  std={np_array.std():.6f}  min={np_array.min():.6f}  max={np_array.max():.6f}")
    plt.hist(np_array, bins=30)
    plt.xlabel("MSE")
    plt.ylabel("count")
    plt.title("Val MSE distribution")
    plt.show()
    return np_array.mean()


if __name__ == "__main__":
    lr = 0.001
    dataset = MIMIIDataset(
        f"{str(DATA_DIR)}/fan/id_00/normal/", DatasetType.TRAIN, take_first_elements=50
    )
    dataset_val = MIMIIDataset(
        f"{str(DATA_DIR)}/fan/id_00/normal/", DatasetType.VAL, take_first_elements=50
    )
    model = WaveformAutoencoder()
    torch.manual_seed(42)
    loss_fn = nn.MSELoss()

    epochs = 3
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    r = get_loss(dataset, model, loss_fn)
    print(f"loss item: {r}")
    for e in range(epochs):
        total_loss = 0
        i = 0
        for batch in dataset:
            batch = batch.unsqueeze(0)
            r = model(batch)
            loss = loss_fn(r, batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            i += 1
        print(total_loss / i)

    r = get_loss(dataset_val, model, loss_fn)
    print(f"validation loss item: {r}")
