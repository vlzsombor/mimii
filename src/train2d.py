import torch
import torch.nn as nn
import torchaudio
import soundfile as sf
from pathlib import Path
from __init__ import DATA_DIR
from dataset import MIMIIDataset
from DatasetType import DatasetType
from model import SpectrogramAutoencoder
import yaml
import numpy as np
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score


def get_loss(dataset, model, loss_fn):
    model.eval()
    losses = []
    with torch.no_grad():
        for b in dataset:
            b = b.unsqueeze(0)
            r = model(b)
            losses.append(loss_fn(r, b).item())
    arr = np.array(losses)
    print(
        f"mean={arr.mean():.6f}  std={arr.std():.6f}  min={arr.min():.6f}  max={arr.max():.6f}"
    )
    return arr.mean()


def score_files(file_paths, model, loss_fn, window_size=1024, stride=512):
    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=16000,
        n_mels=64,
        n_fft=window_size,
        hop_length=512,
        f_min=20,
        f_max=8000,
    )
    model.eval()
    scores = []
    torch.no_grad()
    with torch.no_grad():
        for path in file_paths:
            data, _ = sf.read(path)
            mono = data[:, 0]
            window_losses = []
            for i in range(0, len(mono) - window_size + 1, stride):
                w = mono[i : i + window_size]
                w = (w - w.mean()) / (w.std() + 1e-8)
                t = torch.tensor(w, dtype=torch.float32)
                spec = torch.log(mel_transform(t) + 1e-9).unsqueeze(0).unsqueeze(0)
                r = model(spec)
                window_losses.append(loss_fn(r, spec).item())
            if window_losses:
                scores.append(max(window_losses))
    return np.array(scores)


def collect_files(
    dir_paths: list[str], split="all", test_size=0.2, seed=42
) -> list[Path]:
    all_files = []
    for dir_path in dir_paths:
        print("file " + dir_path)
        files = sorted(f for f in Path(dir_path).iterdir() if f.is_file())[:100]
        if split == "train":
            train_files, _ = train_test_split(
                files, test_size=test_size, random_state=seed
            )
            all_files.extend(train_files)
        elif split == "val":
            _, val_files = train_test_split(
                files, test_size=test_size, random_state=seed
            )
            all_files.extend(val_files)
        else:
            all_files.extend(files)
    return all_files


def get_paths(machine_type: str, datatype: str) -> list[str]:
    BASE = f"{DATA_DIR}/{machine_type}"
    match machine_type:
        case "fan":
            IDS = ["id_00"]
        case "pump":
            IDS = ("id_00", "id_01")
        case _:
            raise NotImplementedError(f"{machine_type} is not implemented")
    return [f"{BASE}/{id_}/{datatype}" for id_ in IDS]


if __name__ == "__main__":
    torch.manual_seed(42)
    with open("config.yml") as f:
        cfg = yaml.safe_load(f)

    app_config = cfg["app"]
    window_size = app_config["window_size"]
    lr = app_config["learning_rate"]
    epochs = app_config["epochs"]
    take_first_n_element = app_config["take_first_n_element"]

    normal_dirs = get_paths(app_config["machine_type"], "normal")
    abnormal_dirs = get_paths(app_config["machine_type"], "abnormal")

    dataset = MIMIIDataset(
        normal_dirs,
        DatasetType.TRAIN,
        take_first_elements=take_first_n_element,
        window_size=window_size,
    )

    model = SpectrogramAutoencoder()
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    loader = DataLoader(dataset, batch_size=32, shuffle=True)
    for e in range(epochs):
        model.train()
        total_loss = 0
        for i, batch in enumerate(loader, 1):
            res = model(batch)
            l = loss_fn(res, batch)
            optimizer.zero_grad()
            l.backward()
            optimizer.step()
            total_loss += l.item()
        print(f"epoch {e + 1}/{epochs}  loss={total_loss / i:.6f}")

    val_files = collect_files(normal_dirs, split="val")
    abnormal_files = collect_files(abnormal_dirs, split="all")

    print("validation")
    val_scores = score_files(val_files, model, loss_fn, window_size=window_size)
    print(
        f"  n={len(val_scores)}  mean={val_scores.mean():.6f}  std={val_scores.std():.6f}  min={val_scores.min():.6f}  max={val_scores.max():.6f}"
    )

    print("defect")
    defect_scores = score_files(abnormal_files, model, loss_fn, window_size=window_size)
    print(
        f"  n={len(defect_scores)}  mean={defect_scores.mean():.6f}  std={defect_scores.std():.6f}  min={defect_scores.min():.6f}  max={defect_scores.max():.6f}"
    )

    labels = np.concatenate([np.zeros(len(val_scores)), np.ones(len(defect_scores))])
    scores = np.concatenate([val_scores, defect_scores])
    print(f"AUC-ROC: {roc_auc_score(labels, scores):.4f}")
