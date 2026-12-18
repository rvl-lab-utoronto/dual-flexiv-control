"""Photometric wrist correction. Optional motion uses past simulated joints."""

import torch
from torch import nn


class WristRGB(nn.Module):
    def __init__(self):
        super().__init__()
        y, x = torch.meshgrid(
            torch.linspace(-1, 1, 126), torch.linspace(-1, 1, 224), indexing="ij"
        )
        self.register_buffer("grid", torch.stack((x, y)), persistent=False)
        layers = []
        channels = 5
        for d in (1, 1, 2, 2, 1):
            layers.extend(
                [nn.Conv2d(channels, 24, 3, padding=d, dilation=d), nn.SiLU()]
            )
            channels = 24
        final = nn.Conv2d(24, 3, 1)
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)
        self.color = nn.Sequential(*layers, final)

    def forward(self, rgb):
        features = torch.cat(
            (2 * rgb - 1, self.grid.expand(len(rgb), -1, -1, -1)), dim=1
        )
        return (rgb + 0.25 * self.color(features).tanh()).clamp(0, 1)

    @classmethod
    def load(cls, path, revision):
        from safetensors import safe_open

        net = cls()
        with safe_open(str(path), framework="pt") as f:
            if f.metadata()["revision"] != revision:
                raise ValueError("wrong wrist calibration revision")
            names = f.keys()
            net.load_state_dict({k: f.get_tensor(k) for k in names})
        return net.eval().cuda()

    @torch.no_grad()
    def apply_rgb(self, images, velocity=None):
        x = (
            torch.as_tensor(images, device=self.grid.device).permute(0, 3, 1, 2).float()
            / 255
        )
        if velocity is None:
            out = self(x)
        else:
            out = self(
                x,
                torch.as_tensor(velocity, device=self.grid.device, dtype=torch.float32),
            )
        return (255 * out).round().byte().permute(0, 2, 3, 1).cpu().numpy()


class MovingWrist(WristRGB):
    """A residual on top of the color calibration, given two recent tool velocities."""

    def __init__(self):
        super().__init__()
        self.color.requires_grad_(False)
        self.motion = nn.Sequential(
            nn.Conv2d(9, 24, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 3, 1),
        )
        nn.init.zeros_(self.motion[-1].weight)
        nn.init.zeros_(self.motion[-1].bias)

    def forward(self, rgb, velocity):
        fixed = super().forward(rgb)
        context = (velocity * 6).clamp(-2, 2)[:, :, None, None].expand(-1, -1, 126, 224)
        x = torch.cat(
            (2 * fixed - 1, self.grid.expand(len(rgb), -1, -1, -1), context), dim=1
        )
        return (fixed + 0.10 * self.motion(x).tanh()).clamp(0, 1)
