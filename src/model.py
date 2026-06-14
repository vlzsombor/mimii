import torch.nn as nn
import torch
import torchaudio


class SpectrogramAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        input_channel = 1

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
            nn.Conv2d(64, 8, kernel_size=3, padding=1, stride=2),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            # nn.Conv2d(64, 8, kernel_size=3, padding=1, stride=2),
            # nn.BatchNorm2d(8),
            # nn.ReLU(),
            # nn.ReLU(),
            # nn.MaxPool2d((2, 2)),  # pool only frequency, preserve time
        )

        self.decoder = nn.Sequential(
            # nn.ConvTranspose2d(8, 64, kernel_size=3, padding=1, stride=2, output_padding=1),
            # nn.BatchNorm2d(64),
            # nn.ReLU(),
            nn.ConvTranspose2d(
                8, 64, kernel_size=3, padding=1, stride=2, output_padding=1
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
            nn.ConvTranspose2d(
                16, input_channel, kernel_size=3, padding=1, stride=2, output_padding=1
            ),
        )

    def forward(self, x):
        z = self.encoder(x)
        out = self.decoder(z)
        return out


class WaveformAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()

        input_channel = 1
        self.encoder = nn.Sequential(
            nn.Conv1d(input_channel, 16, kernel_size=3, padding=1),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2),  # 1024 -> 512
            nn.Conv1d(16, 8, kernel_size=3, padding=1),
            nn.BatchNorm1d(8),
            nn.ReLU(),
            nn.MaxPool1d(2),  # 512 -> 256
            nn.Conv1d(8, 4, kernel_size=3, padding=1),
            nn.BatchNorm1d(4),
            nn.ReLU(),
            nn.MaxPool1d(8),  # 256 -> 32
        )

        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=4),  # 32 → 256
            nn.ConvTranspose1d(
                4, 8, kernel_size=3, stride=2, padding=1, output_padding=1
            ),
            nn.ReLU(),
            nn.ConvTranspose1d(
                8,
                16,
                kernel_size=3,
                stride=2,
                padding=1,
                output_padding=1,
            ),
            nn.ReLU(),
            nn.ConvTranspose1d(
                16,
                input_channel,
                kernel_size=3,
                stride=2,
                padding=1,
                output_padding=1,
            ),
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z)


if __name__ == "__main__":
    model = WaveformAutoencoder()
    torch.manual_seed(42)
    x = torch.randn(2, 1, 1024)
    print("x shape")
    print(x.shape)
    res = model.forward(x)
    print("res shape")
    print(res.shape)
    print("success")
