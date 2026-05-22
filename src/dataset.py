from torch import Tensor
import numpy as np
from torch.utils.data import Dataset
from pathlib import Path
from __init__ import DATA_DIR
from DatasetType import DatasetType
from sklearn.model_selection import train_test_split
import soundfile as sf

"""

Args: 
    folder_path: path to the normal files
    split: train/val
"""


class MIMIIDataset(Dataset):
    def __init__(
        self,
        folder_path: str,
        split: DatasetType,
    ) -> None:
        super().__init__()
        self.windows = self._load(folder_path, split)
        pass

    @staticmethod
    def _load(
        folder_path: str,
        split: DatasetType,
        seed=42,
        stride=512,
        window_size=1024,
        with_normalization=True,
    ):
        folder: Path = Path(folder_path)
        names = [p for p in folder.iterdir() if p.is_file()]
        files_to_analyze, val_files = train_test_split(
            names, test_size=0.2, random_state=seed
        )
        if split == DatasetType.VAL:
            files_to_analyze = val_files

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
        return Tensor(np.array(w))


if __name__ == "__main__":
    dataset = MIMIIDataset(f"{str(DATA_DIR)}/fan/id_00/normal/", DatasetType.VAL)
    print(len(dataset))
    print(dataset[0])
    print(dataset[10])
