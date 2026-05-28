from model import WaveformAutoencoder
from dataset import MIMIIDataset
from __init__ import DATA_DIR
import torch
import torch.nn as nn
from DatasetType import DatasetType

if __name__ == "__main__":
    lr = 0.001
    dataset = MIMIIDataset(
        f"{str(DATA_DIR)}/fan/id_00/normal/", DatasetType.VAL, take_first_elements=10
    )
    model = WaveformAutoencoder()
    torch.manual_seed(42)
    loss_fn = nn.MSELoss()

    epochs = 100
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for e in range(epochs):
        total_loss = 0
        for batch in dataset:
            batch = batch.unsqueeze(0)
            # b_s = batch.unsqueeze(0)
            r = model(batch)
            loss = loss_fn(r, batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(total_loss)
