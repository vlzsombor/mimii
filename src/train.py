import librosa.display
import os
from rms_gate_model import RMSGate, TwoStepModel
import torch
import torch.nn as nn
from torch.utils import data
import torchaudio
import soundfile as sf
from pathlib import Path
from __init__ import DATA_DIR, ROOT
from dataset import MIMIIDataset
from DatasetType import DatasetType
from model import SpectrogramAutoencoder
import yaml
import numpy as np
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt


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


def get_paths(machine_type: str, datatype: str) -> list[str]:
    BASE = f"{DATA_DIR}/{machine_type}"
    match machine_type:
        case "fan":
            IDS = ["id_00"]
        case "pump":
            IDS = ["id_00"]
        case _:
            raise NotImplementedError(f"{machine_type} is not implemented")
    return [f"{BASE}/{id_}/{datatype}" for id_ in IDS]


# def plot_mel_from_raw(window, sample_rate=16000, n_mels=64, hop_length=512):
#     mel_spec_db = librosa.power_to_db(
#         window.detach().numpy(), ref=np.max
#     )  # dB conversion done ONCE
#     plt.figure(figsize=(12, 5))
#     plt.colorbar(label="dB")
#     plt.title("Mel Spectrogram (dB)")
#     plt.tight_layout()
#     plt.show()


def plot_error_map(original, model):
    """original shape: (1, 64, T)"""
    model.eval()
    with torch.no_grad():
        recon = model(original.unsqueeze(0))  # add batch dim if needed
        error = ((recon - original.unsqueeze(0)) ** 2).squeeze().detach().numpy()

    plt.figure(figsize=(12, 5))
    plt.imshow(error, aspect="auto", origin="lower", cmap="hot")
    plt.colorbar(label="Squared Error")
    plt.title("Reconstruction Error Map")
    plt.show()
    return error


def plot(spec):
    spec = spec.squeeze(0).squeeze(0).detach().numpy()  # Shape: [64, 304]
    plt.figure(figsize=(12, 5))
    plt.imshow(spec, aspect="auto", origin="lower", cmap="viridis")
    plt.colorbar(label="Magnitude")
    plt.xlabel("Time Frames")
    plt.ylabel("Frequency Bins")
    plt.title("Spectrogram")
    plt.show()


def get_model(loss_fn, file_path: str, files):
    if os.path.isfile(file_path):
        checkpoint = torch.load(file_path)
        model = SpectrogramAutoencoder()

        model.load_state_dict(checkpoint["model_state_dict"])
        print("Load from file")

        global_mean = checkpoint["global_mean"]
        global_std = checkpoint["global_std"]
        dataset = MIMIIDataset(
            files,
            global_mean=global_mean,
            global_std=global_std,
            frames_per_window=window_size,
        )
        return model, dataset

    first_hundred = files[0:10]
    global_mean, global_std = MIMIIDataset(first_hundred).compute_log_mel_stats()

    print("global mean calculation")
    # print(global_mean.unsqueeze(1), global_std.unsqueeze(1))
    dataset = MIMIIDataset(
        files,
        global_mean=global_mean.unsqueeze(1),
        global_std=global_std.unsqueeze(1),
        frames_per_window=window_size,
    )
    model = SpectrogramAutoencoder()

    return model, dataset


def Train(model, dataset, files_val, abnormal_dirs):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    loader = DataLoader(dataset, batch_size=1, shuffle=True)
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
        if e % 10 == 0 or e == (epochs - 1):
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "global_mean": dataset.global_mean,  # preprocessing stats
                    "global_std": dataset.global_std,
                },
                f"checkpoints/development/spectrogram_ae_{e}.pt",
            )
            test_result(files_val, abnormal_dirs, model, loss_fn)
        print(f"epoch {e + 1}/{epochs}  loss={total_loss / i:.6f}")

    losses = []
    for i, batch in enumerate(loader, 1):
        res = model(batch)
        l = loss_fn(res, batch)
        losses.append(l.detach())
    arr = np.array(losses)
    return (arr.mean(), arr.std())


def test_result(files_val, abnormal_dirs, model, loss_fn, normal_mean: float, normal_std: float):
    dataset_val = MIMIIDataset(
        files_val,
        global_mean=dataset.global_mean,
        global_std=dataset.global_std,
        frames_per_window=window_size,
    )

    abnormal_files, _ = MIMIIDataset.GetFiles(abnormal_dirs, DatasetType.FULL)

    dataset_ab = MIMIIDataset(
        abnormal_files,
        global_mean=dataset.global_mean,
        global_std=dataset.global_std,
        frames_per_window=window_size,
    )
    # plot_error_map(dataset_val[0], model)
    # plot_error_map(dataset_ab[0], model)

    # plot()
    print("validation")
    val_scores = dataset.score_files2(dataset_val, model, loss_fn)
    print(
        f"  n={len(val_scores)}  mean={val_scores.mean():.6f}  std={val_scores.std():.6f}  min={val_scores.min():.6f}  max={val_scores.max():.6f}"
    )

    print("defect")
    defect_scores = dataset.score_files2(dataset_ab, model, loss_fn)
    print(
        f"  n={len(defect_scores)}  mean={defect_scores.mean():.6f}  std={defect_scores.std():.6f}  min={defect_scores.min():.6f}  max={defect_scores.max():.6f}"
    )

    labels = np.concatenate([np.zeros(len(val_scores)), np.ones(len(defect_scores))])
    scores = np.concatenate([val_scores, defect_scores])
    print(f"AUC-ROC: {roc_auc_score(labels, scores):.4f}")

    threshold = normal_mean + normal_std * 2
    val_scores = np.where(val_scores < threshold, 1, 0)
    defect_scores = np.where(defect_scores < threshold, 1, 0)
    scores = np.concatenate([val_scores, defect_scores])
    accuracy = (scores == labels) / len(scores)
    print(accuracy)


def rms(wav: np.ndarray) -> float:
    return float(np.sqrt(np.mean(wav**2)))


if __name__ == "__main__":
    torch.manual_seed(42)
    with open(f"{ROOT}/config.yml") as f:
        cfg = yaml.safe_load(f)

    app_config = cfg["app"]
    window_size = app_config["window_size"]
    lr = app_config["learning_rate"]
    epochs = app_config["epochs"]
    take_first_n_element = app_config["take_first_n_element"]

    normal_dirs = get_paths(app_config["machine_type"], "normal")
    abnormal_dirs = get_paths(app_config["machine_type"], "abnormal")

    loss_fn = nn.MSELoss()
    files, files_val = MIMIIDataset.GetFiles(
        normal_dirs,
        # [f"{str(DATA_DIR)}/fan/id_01/normal/"],
        DatasetType.TRAIN,
        take_first_n_element=app_config["take_first_n_element"],
    )

    abnormal_files, _ = MIMIIDataset.GetFiles(abnormal_dirs, DatasetType.FULL)
    normal_rms_values = []
    for file in files:
        data, _ = sf.read(str(file))
        normal_rms_values.append(rms(data))
    abnormal_rms_values = []

    arr = np.array(normal_rms_values)
    print(
        f"normal: mean_rms={arr.mean():.4f}  std={arr.std():.4f}  min={arr.min():.4f}  max={arr.max():.4f}"
    )
    for file in abnormal_files:
        data, _ = sf.read(str(file))
        abnormal_rms_values.append(rms(data))
    arr = np.array(abnormal_rms_values)
    print(
        f"abnormal: mean_rms={arr.mean():.4f}  std={arr.std():.4f}  min={arr.min():.4f}  max={arr.max():.4f}"
    )

    model, dataset = get_model(loss_fn, app_config["model_path"], files)
    rms_gate = RMSGate(dataset)
    mean, std = 0, 0
    if app_config["train"]:
        mean, std = Train(model, dataset, files_val, abnormal_dirs)
        print(mean, std)

    two_step = TwoStepModel(rms_gate, model, mean, std)
    test_result(files_val, abnormal_dirs, model, loss_fn, 0.36357427, 0.031895824
)
