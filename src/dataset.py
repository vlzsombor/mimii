import math
from pathlib import Path
from typing import List, Optional
import librosa.display
import soundfile as sf
import torch
import torchaudio
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torch import Tensor
from __init__ import DATA_DIR
from DatasetType import DatasetType
import numpy as np
import matplotlib.pyplot as plt
# dataset = FileDataset(train) -> train files
# dataset_val = FileDataset(val) -> val files
# windows = MIMIIDataset(dataset) -> get train batches, dataset etc
# score_files = GetScore(dataset_val)


"""
Args: 
    folder_path: path to the normal files
    split: train/val
"""


class MIMIIDataset(Dataset):
    def score_files(self, file_paths, model, loss_fn, window_size=1024, stride=512):
        model.eval()
        scores = []
        torch.no_grad()
        with torch.no_grad():
            for path in file_paths:
                data, _ = sf.read(path)
                mono = data[:, 0]
                window_losses = []
                for i in range(
                    0, len(mono) - self.frames_per_window + 1, self.hop_length
                ):
                    w = mono[i : i + self.frames_per_window]
                    # w = (w - w.mean()) / (w.std() + 1e-8)
                    t = torch.tensor(w, dtype=torch.float32)
                    spec = (
                        self.get_mel_log_data(t).unsqueeze(0).unsqueeze(0)
                    )  # torch.log(self.mel_transform(t) + 1e-9).unsqueeze(0).unsqueeze(0)
                    r = model(spec)
                    window_losses.append(loss_fn(r, spec).item())
                if window_losses:
                    scores.append(max(window_losses))
        return np.array(scores)

    @staticmethod
    def GetFiles(
        folder_paths: List[str],
        split: DatasetType,
        seed=42,
        take_first_n_element: int = -1,
    ):

        print(take_first_n_element)
        names = [x for fp in folder_paths for x in Path(fp).iterdir() if x.is_file()]

        if take_first_n_element > 0:
            names = names[0:take_first_n_element]

        train_files, test_files = train_test_split(
            names,
            test_size=0.2,
            shuffle=True,
            random_state=seed,
        )
        match split:
            case DatasetType.FULL:
                return names
            case DatasetType.VAL:
                return test_files
            case DatasetType.TRAIN:
                return train_files

    def __init__(
        self,
        files: List[Path],
        frames_per_window=1024,
        hop_length=512,
        global_mean: Optional[Tensor] = None,
        global_std: Optional[Tensor] = None,
    ) -> None:
        super().__init__()
        self.files = files
        # self.windows = self._load(files, split, test_size, window_size=window_size)
        data, _ = sf.read(files[0])

        self.frames_per_window = frames_per_window
        hop_length = frames_per_window / 2
        self.hop_length = int(hop_length)
        self.windows_per_sample = (
            math.floor((len(data) - self.frames_per_window) / self.hop_length) + 1
        )
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=16000,
            n_mels=64,
            n_fft=512,
            hop_length=int(512) // 2,
            f_min=20,
            f_max=8000,
        )
        self.length = len(files) * self.windows_per_sample
        self.global_mean = global_mean
        self.global_std = global_std
        # global_mean, global_std = self.compute_log_mel_stats(
        #     self.files[0:1000]
        # )
        # self.global_mean = global_mean.unsqueeze(1)
        # self.global_std = global_std.unsqueeze(1)
        pass

    def compute_log_mel_stats(self, n_mels=64):
        sum_ = torch.zeros(n_mels)
        sum_sq = torch.zeros(n_mels)
        count = 0

        for path in self.files:
            data, _ = sf.read(path)
            mono = torch.tensor(data[:, 0], dtype=torch.float32)
            n_windows = (len(mono) - self.frames_per_window) // self.hop_length + 1

            for w in range(int(n_windows)):
                start = w * self.hop_length
                window = mono[start : start + self.frames_per_window]
                log_mel = self.get_mel_log_data(window)  # (64, T)

                sum_ += log_mel.sum(dim=1)  # sum over time → (64,)
                sum_sq += (log_mel**2).sum(dim=1)  # (64,)
                count += log_mel.shape[1]  # T time frames

        mean = sum_ / count
        std = torch.sqrt(sum_sq / count - mean**2)
        return mean, std

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        idx = idx
        file_idx = idx // self.windows_per_sample
        remeaning_idx = idx - (self.windows_per_sample * file_idx)
        frame_idx = remeaning_idx * self.hop_length
        path = self.files[file_idx]
        data, _ = sf.read(path)
        mono = torch.tensor(data[:, 0], dtype=torch.float32)
        window = mono[int(frame_idx) : int(frame_idx + self.frames_per_window)]
        # z score todo
        log_mel = self.get_mel_log_data(window)
        return log_mel.unsqueeze(0)

    def get_mel_log_data(self, window):
        log_mel = torch.log(self.mel_transform(window) + 1e-9)
        if self.global_mean is None or self.global_std is None:
            return log_mel
        z_scored = (log_mel - self.global_mean) / self.global_std
        return z_scored

    @staticmethod
    def collect_files(
        dir_paths: list[str], split: DatasetType, test_size=0.2, seed=42
    ) -> list[Path]:
        return MIMIIDataset.GetFiles(dir_paths, split, seed)
        all_files = []
        for dir_path in dir_paths:
            print("file " + dir_path)
            files = sorted(f for f in Path(dir_path).iterdir() if f.is_file())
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


if __name__ == "__main__":
    files = MIMIIDataset.GetFiles(
        [f"{str(DATA_DIR)}/fan/id_00/normal/"], DatasetType.VAL
    )
    dataset = MIMIIDataset(files)
    for i in dataset:
        pass

    print("success")
    # print(r.shape)
    # print(r)
