import torch
import torch.nn as nn

def get_activation(activation="relu"):
    if activation == "relu":
        return nn.ReLU()

    elif activation == "leaky_relu":
        return nn.LeakyReLU(negative_slope=0.01)

    elif activation == "silu":
        return nn.SiLU()

    else:
        raise ValueError(f"Unknown activation: {activation}")


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, activation="relu"):
        super().__init__()

        self.layer = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            get_activation(activation),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            get_activation(activation)
        )

    def forward(self, x):
        return self.layer(x)


class Down(nn.Module):
    def __init__(self, in_channels, out_channels, activation="relu"):
        super().__init__()

        self.layer = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels, activation)
        )

    def forward(self, x):
        return self.layer(x)


class Up(nn.Module):
    def __init__(self, in_channels, out_channels, activation="relu"):
        super().__init__()

        self.up = nn.ConvTranspose2d(
            in_channels, out_channels,
            kernel_size=2, stride=2
        )

        self.conv = DoubleConv(out_channels * 2, out_channels, activation)

    def forward(self, x1, skip):
        x1 = self.up(x1)
        x = torch.cat([x1, skip], dim=1)

        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, in_channels=3, num_classes=8, activation="relu", base_channels=16):
        super().__init__()

        c1 = base_channels
        c2 = c1 * 2
        c3 = c2 * 2
        c4 = c3 * 2
        c5 = c4 * 2

        # Encoder
        self.initial = DoubleConv(in_channels, c1, activation)
        self.down1 = Down(c1, c2, activation)
        self.down2 = Down(c2, c3, activation)
        self.down3 = Down(c3, c4, activation)

        # Bottleneck
        self.down4 = Down(c4, c5, activation)

        # Decoder
        self.up1 = Up(c5, c4, activation)
        self.up2 = Up(c4, c3, activation)
        self.up3 = Up(c3, c2, activation)
        self.up4 = Up(c2, c1, activation)

        # Output layer
        self.output = nn.Conv2d(c1, num_classes, kernel_size=1)

    def forward(self, x):

        # Encoder
        x1 = self.initial(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)

        # Bottleneck
        x5 = self.down4(x4)

        # Decoder with skip connections
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        # Output logits
        return self.output(x)