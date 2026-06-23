from torch.utils.data import Dataset, DataLoader
import soundfile as sf
import torchaudio
import torch


class MIMIIDataset(Dataset):
    def __init__(self, files_path) -> None:
        super().__init__()
        _, sr = sf.read(files_path[0])
        self.data_transoform = DataTransform(sr)
        self.files = files_path

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = self.files[idx]
        data, _ = sf.read(path)
        return self.data_transoform.transforms(data)

    def get_loader(self):
        return DataLoader(self, batch_size=32, shuffle=False)


class DataTransform:
    def __init__(self, sample_rate=16000):
        n_fft = 1024
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_mels=64,
            n_fft=n_fft,
            hop_length=int(n_fft) // 2,
            f_min=20,
            f_max=8000,
        )

    def get_mel_log_data(self, window):
        log_mel = torch.log(self.mel_transform(window) + 1e-9)
        return log_mel


    def transforms(self, data):
        mono = torch.tensor(data[:, 0], dtype=torch.float32)
        wav = mono / (mono.pow(2).mean().sqrt() + 1e-8)
        log_mel = self.get_mel_log_data(wav)
        number_of_samples = log_mel.shape[1]
        cut_index = number_of_samples - (number_of_samples % 16)
        raw = log_mel[:, :cut_index]
        return raw.unsqueeze(0)
