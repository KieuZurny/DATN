"""Length-independent multi-scale squeeze/excitation classifier building blocks."""
import torch
from torch import nn


def _groups(channels):
    for g in (8, 4, 2, 1):
        if channels % g == 0:
            return g
    return 1


class SEBlock1D(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(1, channels // 8)
        self.net = nn.Sequential(nn.Linear(channels, hidden), nn.GELU(), nn.Linear(hidden, channels), nn.Sigmoid())

    def forward(self, x):
        return x * self.net(x.mean(-1)).unsqueeze(-1)


class SEResBlock1D(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        width = max(1, cout // 4)
        self.paths = nn.ModuleList([nn.Conv1d(cin, width, k, padding=(k // 2) * d, dilation=d)
                                    for k, d in [(1, 1), (5, 1), (3, 8)]])
        self.merge = nn.Sequential(nn.GroupNorm(_groups(width * 3), width * 3), nn.GELU(), nn.Conv1d(width * 3, cout, 1), nn.GroupNorm(_groups(cout), cout))
        self.se = SEBlock1D(cout)
        self.skip = nn.Identity() if cin == cout else nn.Conv1d(cin, cout, 1)
        self.activation = nn.GELU()

    def forward(self, x):
        return self.activation(self.skip(x) + self.se(self.merge(torch.cat([p(x) for p in self.paths], 1))))


class QuadMomentPool1d(nn.Module):
    def __init__(self, moment_version='signed'):
        super().__init__()
        self.moment_version = moment_version

    def forward(self, x):
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            if x.dtype in (torch.float16, torch.bfloat16):
                x = x.float()
            mu = x.mean(-1, keepdim=True)
            centered = x - mu
            variance = centered.square().mean(-1, keepdim=True)
            std = (variance + 1e-6).sqrt()
            if self.moment_version == 'absolute':
                third = (centered.abs().pow(3).mean(-1, keepdim=True) + 1e-6).pow(1 / 3)
            else:
                m3 = centered.pow(3).mean(-1, keepdim=True)
                third = m3.sign() * ((m3.abs() + 1e-6).pow(1 / 3) - 0.01)
            fourth = ((centered / std).clamp(-30, 30).pow(4).mean(-1, keepdim=True) + 1e-6).pow(.25)
            return torch.cat([mu, std, third, fourth], 1)
