from typing import Optional
import torch
import torch.nn as nn
import torchaudio
import numpy as np
from dataset import MIMIIDataset


class SpectrogramAutoencoder(nn.Module):
    def __init__(self, loss_fn, normal_dateset: MIMIIDataset):
        super().__init__()
        input_channel = 1
        self.normal_dataset = normal_dateset
        self.loss_fn = loss_fn
        self.normal_mean: Optional[float] = None
        self.normal_std: Optional[float] = None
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

    def predict(self, x):
        if self.normal_std is None and self.normal_mean is None:
            self.get_threshold()
        if self.normal_std is not None and self.normal_mean is not None:
            threshold = (self.normal_std * 2) + self.normal_mean
            v = self(x)
            l = self.loss_fn(v, x)
            r = l < threshold
            return r
        raise Exception("threshold calculation error")

    def get_threshold(self):
        losses = []
        for batch in self.normal_dataset.get_loader():
            res = self(batch)
            l = self.loss_fn(res, batch)
            losses.append(l.detach())
        arr = np.array(losses)
        mean = arr.mean()
        std = arr.std()
        self.normal_mean = mean
        self.normal_std = std
        return (mean + std * 2, mean, std)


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
