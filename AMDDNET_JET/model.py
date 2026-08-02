import torch
import torch.nn as nn
import torch.nn.functional as F


# -----------------------------------
# Residual Block
# -----------------------------------
class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1)
        )

    def forward(self, x):
        return x + self.block(x)


# -----------------------------------
# Feature Extraction
# -----------------------------------
class FeatureExtraction(nn.Module):
    def __init__(self, channels=64, n_blocks=3):
        super().__init__()
        layers = [nn.Conv2d(3, channels, 3, padding=1)]
        for _ in range(n_blocks):
            layers.append(ResBlock(channels))
        layers.append(nn.Conv2d(channels, channels, 3, padding=1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# -----------------------------------
# Rain Property Estimation
# -----------------------------------
class RainPropertyEstimator(nn.Module):
    def __init__(self, channels=64):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, 128),
            nn.ReLU(),
            nn.Linear(128, 3)
        )

    def forward(self, x):
        f = self.conv(x)
        g = self.pool(f).flatten(1)
        props = self.fc(g)
        direction = props[:, 0]
        scale = props[:, 1]
        density = props[:, 2]
        return direction, scale, density


# -----------------------------------
# VDSM Module
# -----------------------------------
class VDSM(nn.Module):
    def __init__(self, channels=64):
        super().__init__()
        self.vertical = nn.Sequential(
            nn.Conv2d(channels, channels, (7, 1), padding=(3, 0)),
            nn.Conv2d(channels, channels, (5, 1), padding=(2, 0)),
            nn.Conv2d(channels, channels, (3, 1), padding=(1, 0))
        )
        self.horizontal = nn.Sequential(
            nn.Conv2d(channels, channels, (1, 7), padding=(0, 3)),
            nn.Conv2d(channels, channels, (1, 5), padding=(0, 2)),
            nn.Conv2d(channels, channels, (1, 3), padding=(0, 1))
        )
        self.diag45 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=2, dilation=2)
        )
        self.diag135 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=3, dilation=3)
        )
        self.fuse = nn.Conv2d(channels * 4, channels, kernel_size=3, padding=1)

    def forward(self, x):
        fv = self.vertical(x)
        fh = self.horizontal(x)
        fd1 = self.diag45(x)
        fd2 = self.diag135(x)
        out = torch.cat([fv, fh, fd1, fd2], dim=1)
        out = self.fuse(out)
        return out


# -----------------------------------
# Directional Processing
# -----------------------------------
class DirectionalBlock(nn.Module):
    def __init__(self, channels=64):
        super().__init__()
        self.v = nn.Conv2d(channels, channels, (7, 1), padding=(3, 0))
        self.h = nn.Conv2d(channels, channels, (1, 7), padding=(0, 3))
        self.d = nn.Conv2d(channels, channels, 3, padding=2, dilation=2)

    def forward(self, x):
        fv = self.v(x)
        fh = self.h(x)
        fd = self.d(x)
        return fv, fh, fd


# -----------------------------------
# Adaptive Fusion
# -----------------------------------
class AdaptiveFusion(nn.Module):
    def __init__(self, channels=64):
        super().__init__()

        self.weight_gen = nn.Sequential(
            nn.Conv2d(channels * 3, channels, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, 3, 1),
            nn.Sigmoid()
        )

        self.prop_fc = nn.Sequential(
            nn.Linear(3, 16),
            nn.ReLU(inplace=True),
            nn.Linear(16, 3)
        )

        self.refine = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, fv, fh, fd, direction, scale, density):
        cat = torch.cat([fv, fh, fd], dim=1)
        weights = self.weight_gen(cat)

        props = torch.stack([direction, scale, density], dim=1)
        p = self.prop_fc(props)
        p = torch.softmax(p, dim=1)
        p = p.unsqueeze(-1).unsqueeze(-1)

        weights = weights * p
        weights = weights / (weights.sum(dim=1, keepdim=True) + 1e-6)

        wv = weights[:, 0:1]
        wh = weights[:, 1:2]
        wd = weights[:, 2:3]

        fused = wv * fv + wh * fh + wd * fd
        fused = self.refine(fused)

        return fused


# -----------------------------------
# Simple CBAM
# -----------------------------------
class CBAM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // 8, 1),
            nn.ReLU(),
            nn.Conv2d(channels // 8, channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        attn = self.ca(x)
        return x * attn


# -----------------------------------
# Refinement
# -----------------------------------
class RefinementBlock(nn.Module):
    def __init__(self, channels=64):
        super().__init__()
        self.rb1 = ResBlock(channels)
        self.cbam = CBAM(channels)
        self.rb2 = ResBlock(channels)
        self.out = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x):
        res = self.rb1(x)
        res = self.cbam(res)
        res = self.rb2(res)
        res = self.out(res)
        return x + res


# -----------------------------------
# Rain Residual Head
# -----------------------------------
class RainResidualHead(nn.Module):
    def __init__(self, channels=64):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, 3, 3, padding=1)
        )

    def forward(self, x):
        return self.head(x)


# -----------------------------------
# AMDDNet
# -----------------------------------
class AMDDNet(nn.Module):
    def __init__(self, channels=128):
        super().__init__()
        self.feature = FeatureExtraction(channels)
        self.rpe = RainPropertyEstimator(channels)
        self.vdsm = VDSM(channels)
        self.direction = DirectionalBlock(channels)
        self.fusion = AdaptiveFusion(channels)
        self.refine = RefinementBlock(channels)

        self.context = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(channels, channels, 3, padding=2, dilation=2),
            nn.ReLU(inplace=True),

            nn.Conv2d(channels, channels, 3, padding=4, dilation=4),
        )

        self.rain_head = RainResidualHead(channels)

    def forward(self, x):
        f0 = self.feature(x)

        direction, scale, density = self.rpe(f0)

        fvdsm = self.vdsm(f0)
        fv, fh, fd = self.direction(fvdsm)

        fused = self.fusion(
            fv,
            fh,
            fd,
            direction,
            scale,
            density
        )

        refined = self.refine(fused)
        refined = refined + self.context(refined)

        rain = self.rain_head(refined)
        derained = torch.clamp(x - rain, 0, 1)

        return {
            "derained": derained,
            "rain": rain,
            "direction": direction,
            "scale": scale,
            "density": density
        }