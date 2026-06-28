from sklearn.metrics import roc_auc_score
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
import wandb


def get_ids(machine_type):
    match machine_type:
        case "fan":
            return ["id_02"]
        case "pump":
            return ["id_00"]


def get_paths(machine_type: str, datatype: str) -> list[str]:
    # BASE = f"{DATA_DIR}/0_dB_fan/{machine_type}"
    BASE = f"{DATA_DIR}/{machine_type}"
    IDS = get_ids(machine_type)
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


def train(model, dataset, epochs, dataset_val, dataset_ab):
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
            # threshold !!!
            torch.save(
                {"model_state_dict": model.state_dict()},
                f"checkpoints/model_{e}.pt",
            )
            model.normal_mean = None
            test(model, dataset_val, dataset_ab, 1)


def test(model, val_dataset, ab_dataset, multiply):
    values_val = []
    scores_val = []
    model.multiply = multiply
    sensitivity = 1
    for e in val_dataset:
        e = e.unsqueeze(0)
        value, score = model.predict(e, sensitivity)
        values_val.append(value)
        scores_val.append(score.detach())

    res_val = sum(1 for x in values_val if x)
    print(f"res_val: {res_val / len(values_val)}")

    values_ab = []
    scores_ab = []
    for e in ab_dataset:
        e = e.unsqueeze(0)
        value, score = model.predict(e, sensitivity)
        values_ab.append(not bool(value))
        scores_ab.append(score.detach())

    res_ab = sum(1 for x in values_ab if x)
    print(f"res_ab: {res_ab / len(values_ab)}")
    print(f"res all {(res_val + res_ab) / (len(values_ab) + len(values_val))}")
    aa = (res_val / len(values_val) + res_ab / len(values_ab)) / 2
    print(f"res all/2 {aa}")

    labels = np.concatenate([np.zeros(len(scores_val)), np.ones(len(scores_ab))])
    scores = np.concatenate([scores_val, scores_ab])
    auc = roc_auc_score(labels, scores)
    print(f"auc {auc}")
    print(f"len val:{len(values_val)} len ab:{len(values_ab)}")
    print("############################")
    return aa


def onnx_export(model, name):

    example_inputs = (torch.randn(1, 1, 64, 304),)
    onnx_program = torch.onnx.export(model, example_inputs, dynamo=True)
    onnx_program.save(f"{name}.onnx")


def get_normal():
    app_config = get_config()
    normal_dirs = get_paths(app_config["machine_type"], "normal")
    train_files, val = get_files(
        normal_dirs, "", take_first_n_element=app_config["take_first_n_element"]
    )
    return MIMIIDataset(train_files)


def get_config():
    with open(f"{ROOT}/config.yml") as f:
        cfg = yaml.safe_load(f)
    return cfg["app"]


def get_model(path: str):
    normal_dataset = get_normal()
    model = SpectrogramAutoencoder(normal_dataset)
    if os.path.isfile(path):
        checkpoint = torch.load(path)
        model.load_state_dict(checkpoint["model_state_dict"])

    return model


def main(multiply):
    torch.manual_seed(42)
    app_config = get_config()
    normal_dirs = get_paths(app_config["machine_type"], "normal")
    abnormal_dirs = get_paths(app_config["machine_type"], "abnormal")

    train_files, val = get_files(
        normal_dirs, "", take_first_n_element=app_config["take_first_n_element"]
    )
    _, abnormal = get_files(
        abnormal_dirs,
        "FULL",
        take_first_n_element=app_config["take_first_n_element"],
    )
    dataset = MIMIIDataset(train_files)
    model = get_model(app_config["model_path"])

    dataset_val = MIMIIDataset(val)
    dataset_ab = MIMIIDataset(abnormal)
    if app_config["train"]:
        train(model, dataset, app_config["epochs"], dataset_val, dataset_ab)
    if app_config["onnx_export"]:
        print("!!!!!")
        mean, std = model.get_threshold()

        normal_dirs = get_paths(app_config["machine_type"], "normal")
        onnx_export(
            model,
            f"threshold_{mean:.4f}_{std:.6f}_{app_config['machine_type']}_{'normal'}_{get_ids(app_config['machine_type'])[0]}",
        )
    return test(model, dataset_val, dataset_ab, multiply)


if __name__ == "__main__":
    main(1.25)

# def wandb_fun():
#     with wandb.init(project="mimii-autoencoder") as run:
#         accuracy = main(run.config.x)
#         wandb.log({"score": accuracy})


# sweep_configuration = {
#     "method": "bayes",
#     "metric": {"goal": "maximize", "name": "score"},
#     "parameters": {"x": {"max": 5.0, "min": 0.5}},
# }
#
# sweep_id = wandb.sweep(sweep=sweep_configuration, project="mimii-autoencoder")
# wandb.agent(sweep_id, function=wandb_fun, count=10)
