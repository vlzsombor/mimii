from torch import Tensor
import numpy as np
from torch.utils.data import Dataset
from pathlib import Path
from __init__ import DATA_DIR
from DatasetType import DatasetType
from sklearn.model_selection import train_test_split
import soundfile as sf
import torchaudio
import torch
from typing import List

"""

Args: 
    folder_path: path to the normal files
    split: train/val
"""


class MIMIIDataset(Dataset):
    def __init__(
        self,
        folder_path: List[str],
        split: DatasetType,
        test_size=0.2,
        take_first_elements=0,
        window_size=1024,
    ) -> None:
        super().__init__()
        if split == DatasetType.VAL:
            raise ValueError(
                "Validation split is not allowed in MIMIIDataset. "
                "Use the separate evaluation pipeline (e.g., score_files) for validation."
            )
        self.windows = []
        for path in folder_path:
            r = self._load(path, split, test_size, window_size=window_size)
            self.windows.extend(r)
        if take_first_elements > 0:
            self.windows = self.windows[:take_first_elements]
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=16000,  # MIMII Standard
            n_mels=64,  # Psychoakustisch effizient
            n_fft=window_size,  # ~64ms Fenster @ 16kHz; must be < window_size (1024)
            hop_length=512,  # 50% Überlappung
            f_min=20,  # menschliches Hörlimit unten
            f_max=8000,  # obere Grenze für Maschinengeräusche
        )
        pass

    @staticmethod
    def _load(
        folder_path: str,
        split: DatasetType,
        test_size: float,
        seed=42,
        stride=512,
        window_size=1024,
        with_normalization=True,
    ):
        folder: Path = Path(folder_path)
        if split == DatasetType.VAL:
            raise ValueError(
                "Validation split is not allowed in MIMIIDataset. "
                "Use the separate evaluation pipeline (e.g., score_files) for validation."
            )
        names = [p for p in folder.iterdir() if p.is_file()]

        print(len(names))
        files_to_analyze, val_files = train_test_split(
            names, test_size=test_size, random_state=seed
        )
        if split == DatasetType.VAL:
            files_to_analyze = val_files
        if split == DatasetType.FULL:
            files_to_analyze = names

        sliding_windows = []
        for f in files_to_analyze:
            data, sample_rate = sf.read(f)
            mono = data[:, 0]
            for i in range(0, len(mono), stride):
                window = mono[i : i + window_size]
                if len(window) == window_size:
                    if with_normalization:
                        window -= window.mean(axis=0)
                        window /= window.std(axis=0) + 1e-8
                    sliding_windows.append(window)

        return sliding_windows

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        w = self.windows[idx]
        res = Tensor(np.array(w))
        return torch.log(self.mel_transform(res) + 1e-9).unsqueeze(0)

    
    @staticmethod
    def collect_files(
        dir_paths: list[str],
        split="all",
        test_size=0.2,
        seed=42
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


if __name__ == "__main__":
    dataset = MIMIIDataset([f"{str(DATA_DIR)}/fan/id_00/normal/"], DatasetType.VAL)
    print(len(dataset))
    print(dataset[0])
    print(dataset[10])
