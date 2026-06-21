import os
from torch.utils.data import DataLoader
from __init__ import DATA_DIR, ROOT
import yaml
from sklearn.model_selection import train_test_split
from pathlib import Path
from model import SpectrogramAutoencoder
import torch.nn as nn
import numpy as np
import torch
from dataset import MIMIIDataset


def get_paths(machine_type: str, datatype: str) -> list[str]:
    BASE = f"{DATA_DIR}/{machine_type}"
    IDS = []
    match machine_type:
        case "fan":
            IDS = ["id_00"]
        case "pump":
            IDS = ["id_00"]
    return [f"{BASE}/{id_}/{datatype}" for id_ in IDS]


def get_files(dirs, split, take_first_n_element=-1, seed=42):
    names = [x for fp in dirs for x in Path(fp).iterdir() if x.is_file()]
    if take_first_n_element > 0:
        names = names[0:take_first_n_element]

    match split:
        case "FULL":
            return names, names
        case _:
            return train_test_split(
                names, test_size=0.2, shuffle=False, random_state=seed
            )


def get_model(path: str, normal_dataset):
    model = SpectrogramAutoencoder(nn.MSELoss(), normal_dataset)
    if os.path.isfile(path):
        checkpoint = torch.load(path)
        model.load_state_dict(checkpoint["model_state_dict"])

    return model





def Train(model, dataset, epochs):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loader = dataset.get_loader()
    for e in range(epochs):
        model.train()
        total_loss = 0

        for i, batch in enumerate(loader, 1):
            res = model(batch)
            l = model.loss_fn(res, batch)
            optimizer.zero_grad()
            l.backward()
            optimizer.step()
            total_loss += l.item()
        if e % 10 == 0:
            print(f"epoch {e + 1}/{epochs} loss={total_loss / i:.6f}")
            threshold(model, dataset)
            torch.save(
                {"model_state_dict": model.state_dict()},
                f"checkpoints/model_{e}.pt",
            )
    threshold(model, dataset)


def test(model, val_dataset, ab_dataset):
    values = []
    for e in val_dataset.get_loader():
        values.append(bool(model.predict(e)))

    for e in ab_dataset.get_loader():
        values.append(not bool(model.predict(e)))

    res = sum(1 for x in values if x) / len(values)
    print(res)


if __name__ == "__main__":
    torch.manual_seed(42)
    with open(f"{ROOT}/config.yml") as f:
        cfg = yaml.safe_load(f)

    app_config = cfg["app"]
    normal_dirs = get_paths(app_config["machine_type"], "normal")
    abnormal_dirs = get_paths(app_config["machine_type"], "abnormal")

    train, val = get_files(
        normal_dirs, "", take_first_n_element=app_config["take_first_n_element"]
    )
    _, abnormal = get_files(
        abnormal_dirs, "FULL", take_first_n_element=app_config["take_first_n_element"]
    )
    dataset = MIMIIDataset(train)
    model = get_model(app_config["model_path"], dataset)

    if app_config["train"]:
        Train(model, dataset, app_config["epochs"])
    test(model, MIMIIDataset(val), MIMIIDataset(abnormal))
