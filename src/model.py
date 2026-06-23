from typing import Optional
import torch
import torch.nn as nn
import torchaudio
import numpy as np
from dataset import MIMIIDataset


class SpectrogramAutoencoder(nn.Module):
    def __init__(self, normal_dateset: MIMIIDataset):
        super().__init__()
        input_channel = 1
        self.multiply = 1
        self.normal_dataset = normal_dateset
        self.loss_fn = nn.MSELoss()
        self.normal_mean: Optional[float] = None
        self.normal_std: Optional[float] = None
        self.top_rms: Optional[float] = None
        self.encoder = nn.Sequential(
            nn.Conv2d(input_channel, 16, kernel_size=3, padding=1, stride=2),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1, stride=2),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, stride=2),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, stride=2),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(
                64, 64, kernel_size=3, padding=1, stride=2, output_padding=1
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.ConvTranspose2d(
                64, 32, kernel_size=3, padding=1, stride=2, output_padding=1
            ),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.ConvTranspose2d(
                32, 16, kernel_size=3, padding=1, stride=2, output_padding=1
            ),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.ConvTranspose2d(
                16, input_channel, kernel_size=3, padding=1, stride=2, output_padding=1
            ),
        )

    def forward(self, x):
        z = self.encoder(x)
        out = self.decoder(z)
        return out

    @staticmethod
    def get_rms(input):
        return float(np.sqrt(np.mean(input.detach().numpy() ** 2)))

    @torch.inference_mode()
    def predict(self, x, sensitivity=1.0):
        self.eval()
        if self.normal_std is None or self.normal_mean is None or self.top_rms is None:
            self.get_threshold()
        if self.normal_std is not None and self.normal_mean is not None:
            # rms = self.get_rms(x)
            # if rms > self.top_rms.real:
            #     return False
            v = self(x)
            l = self.loss_fn(v, x)
            r = l < (self.threshold * sensitivity)
            # if not r:
            #     print(f"{threshold} : {l}")
            self.train(True)
            return (r, l)
        raise Exception("threshold calculation error")

    @torch.inference_mode()
    def get_threshold(self):
        self.eval()
        losses = []
        rmss = []
        for batch in self.normal_dataset:
            batch = batch.unsqueeze(0)
            res = self(batch)
            l = self.loss_fn(res, batch)
            losses.append(l.detach())
            rmss.append(self.get_rms(batch))
        arr = np.array(losses)
        mean = arr.mean()
        std = arr.std()
        threshold = np.percentile(losses, 90)
        self.top_rms = np.percentile(rmss, 100)
        self.normal_mean = mean
        self.normal_std = std
        self.threshold = threshold  # (self.normal_std * multiply) + self.normal_mean
        self.train(True)
        print("threshold: " + str(threshold))
        return (mean, std)


# if __name__ == "__main__":
#     model = WaveformAutoencoder()
#     torch.manual_seed(42)
#     x = torch.randn(2, 1, 1024)
#     print("x shape")
#     print(x.shape)
#     res = model.forward(x)
#     print("res shape")
#     print(res.shape)
#     print("success")
