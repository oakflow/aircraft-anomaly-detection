import torch
from torch import nn

class Autoencoder(nn.Module):
    """
    Encoder: 128x32 chunk -> 32 numbers
    Decoder: 32 numbers -> rebuilt 128x32 chunk
    """

    def __init__(self, latent_size):
        super().__init__()

        # each stride-2 conv halves height and width
        # 1x128x32 -> 16x64x16 -> 32x32x8 -> 64x16x4
        self.encoder_conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU()
        )
        self.encoder_fc = nn.Linear(64 * 16 * 4, latent_size)

        # mirror image of the encoder, each transposed conv doubles height and width
        self.decoder_fc = nn.Linear(latent_size, 64 * 16 * 4)
        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(16, 1, kernel_size=3, stride=2, padding=1, output_padding=1)
            # no activation at the end, normalized values can be negative
        )


    def encode(self, x):
        x = self.encoder_conv(x)
        x = x.flatten(start_dim=1) # (batch, 64*16*4)
        return self.encoder_fc(x) # (batch, latent_size)

    def decode(self, z):
        x = torch.relu(self.decoder_fc(z))
        x = x.view(-1, 64, 16, 4) # back to (batch, 64, 16, 4)
        return self.decoder_conv(x) # (batch, 1, 128, 32)


    def forward(self, x):
        return self.decode(self.encode(x))