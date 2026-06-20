import torch
import numpy as np
from torch.utils.data import DataLoader

from dataset import DatasetType, MIMIIDataset
from __init__ import DATA_DIR
from model import SpectrogramAutoencoder


class RMSGate:
    def __init__(self, normal_dataset: MIMIIDataset):
        loader = DataLoader(normal_dataset)
        all_data = []
        for batch in normal_dataset:
            # data = batch[0].view(-1)
            # rms = torch.sqrt(torch.mean(data.float() ** 2))
            input = batch.detach().numpy()
            rms = float(np.sqrt(np.mean(input**2)))
            all_data.append(rms)

        arr = np.array(all_data)
        flat = arr.ravel()
        mean_top1 = np.percentile(flat, 90)
        print(mean_top1)
        self.mean_top = mean_top1
        pass

    def predict(self, input):
        input = input.detach().numpy()
        rms = float(np.sqrt(np.mean(input**2)))
        return bool(rms < self.mean_top)


if __name__ == "__main__":
    path = f"{str(DATA_DIR)}/pump/id_04/"
    files, files_val = MIMIIDataset.GetFiles(
        [f"{path}normal/"],
        DatasetType.TRAIN,
        take_first_n_element=-1,
    )
    dataset = MIMIIDataset(files)
    dataset_val = MIMIIDataset(files_val)
    rms_gate = RMSGate(dataset)

    print(rms_gate.mean_top)
    _, files_ab = MIMIIDataset.GetFiles([f"{path}/abnormal/"], DatasetType.FULL)
    dataset_ab = MIMIIDataset(files_ab)

    results = []
    count = 0
    for ab in dataset_ab:
        res = rms_gate.predict(ab)
        count = count + 1
        results.append(not res)

    for ab in dataset_val:
        res = rms_gate.predict(ab)
        results.append(res)
        count = count + 1
    true_count = sum(x is True for x in results)

    print(true_count)
    print(true_count / count)
    pass


class TwoStepModel:
    def __init__(
        self, rms_gate: RMSGate, spectrogram: SpectrogramAutoencoder, mean, std
    ):
        self.spectrogram = spectrogram
        self.rms_gate = rms_gate
        self.threshold = mean + std * 1

    def predict(self, data):
        if not self.rms_gate.predict(data):
            return 0.0
        return self.spectrogram(data) < self.threshold
