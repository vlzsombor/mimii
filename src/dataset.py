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
from model import SpectrogramAutoencoder
from torch.utils.data import DataLoader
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
    def score_files(self, dataset, model, loss_fn, window_size=1024, stride=512):
        model.eval()
        torch.no_grad()
        window_losses = []
        with torch.no_grad():
            loader = DataLoader(dataset, batch_size=1, shuffle=True)
            for path in loader:
                r = model(path)
                window_losses.append(loss_fn(r, path).item())
                # error_map = (r - path) ** 2              # per-pixel squared error: (1, 64, 313)
                # score = torch.quantile(error_map.flatten(), 0.95).item()   # 95th percentile
                # window_losses.append(score)
        return np.array(window_losses)

    def score_files2(
        self, file_dataset, model, loss_fn, window_samples=32767, hop_samples=1024
    ):
        return self.score_files(file_dataset, model, loss_fn)
        model.eval()
        scores = []
        with torch.no_grad():
            for path in file_dataset.files:
                data, _ = sf.read(str(path))
                audio = data[:, 0] if data.ndim == 2 else data
                audio = torch.tensor(audio, dtype=torch.float32)

                window_losses = []
                for start in range(0, len(audio) - window_samples + 1, hop_samples):
                    window = audio[start : start + window_samples]
                    # mel shape: (64, T) → (1, 1, 64, T) for Conv2d
                    mel = self.get_mel_log_data(window).unsqueeze(0).unsqueeze(0)
                    recon = model(mel)
                    loss = loss_fn(recon, mel).item()
                    window_losses.append(loss)

                # max-per-window → file score
                scores.append(max(window_losses) if window_losses else 0.0)
        return np.array(scores)

    @staticmethod
    def GetFiles(
        folder_paths: List[str],
        split: DatasetType,
        seed=42,
        take_first_n_element: int = -1,
    ):
        names = [x for fp in folder_paths for x in Path(fp).iterdir() if x.is_file()]
        if take_first_n_element > 0:
            names = names[0:take_first_n_element]
        print("number of files " + str(len(names)))
        train_files, test_files = train_test_split(
            names,
            test_size=0.2,
            shuffle=False,
            random_state=seed,
        )
        match split:
            case DatasetType.FULL:
                return names, names
            case DatasetType.VAL | DatasetType.TRAIN:
                return train_files, test_files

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
        n_fft = 1024
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=16000,
            n_mels=64,
            n_fft=n_fft,
            hop_length=int(n_fft) // 2,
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
        return len(self.files)

    def __getitem__(self, idx):
        idx = idx
        path = self.files[idx]
        data, _ = sf.read(path)
        mono = torch.tensor(data[:, 0], dtype=torch.float32)
        wav = mono / (mono.pow(2).mean().sqrt() + 1e-8)
        log_mel = self.get_mel_log_data(wav)
        number_of_samples = log_mel.shape[1]
        cut_index = number_of_samples - (number_of_samples % 16)

        raw = log_mel[:, :cut_index]
        # raw = (raw - raw.mean()) / (raw.std() + 1e-8)
        return raw.unsqueeze(0)

        # file_idx = idx // self.windows_per_sample
        # remeaning_idx = idx - (self.windows_per_sample * file_idx)
        # frame_idx = remeaning_idx * self.hop_length
        # path = self.files[file_idx]
        # data, _ = sf.read(path)
        # mono = torch.tensor(data[:, 0], dtype=torch.float32)
        # window = mono[int(frame_idx) : int(frame_idx + self.frames_per_window)]
        # # z score todo
        # log_mel = self.get_mel_log_data(window)
        # return log_mel.unsqueeze(0)

    def get_mel_log_data(self, window):
        log_mel = torch.log(self.mel_transform(window) + 1e-9)
        if self.global_mean is None or self.global_std is None:
            return log_mel
        z_scored = (log_mel - self.global_mean) / self.global_std
        return z_scored

    def plot_spectrogram(self, mel_signal):
        spectrogram = np.abs(mel_signal)
        power_to_db = librosa.power_to_db(spectrogram, ref=np.min)
        plt.figure(figsize=(8, 7))
        librosa.display.specshow(
            power_to_db,
            sr=self.mel_transform.sample_rate,
            x_axis="time",
            y_axis="mel",
            cmap="magma",
            hop_length=self.mel_transform.hop_length,
            fmax=self.mel_transform.f_max,
            fmin=self.mel_transform.f_min,
        )
        plt.colorbar(label="dB")
        plt.title("Mel-Spectrogram (dB)", fontdict=dict(size=18))
        plt.xlabel("Time", fontdict=dict(size=15))
        plt.ylabel("Frequency", fontdict=dict(size=15))
        plt.show()


if __name__ == "__main__":
    _, files = MIMIIDataset.GetFiles(
        [f"{str(DATA_DIR)}/fan/id_00/normal/"], DatasetType.VAL
    )
    dataset = MIMIIDataset(files)
    first = dataset[0]
    print(first.shape)
    # dataset.plot_spectrogram(first)
    first_unsqueez = first.unsqueeze(0)

    # print(first_unsqueez.shape)
    model = SpectrogramAutoencoder()
    res = model(first_unsqueez)
    # print(res.shape)
    print("success")
