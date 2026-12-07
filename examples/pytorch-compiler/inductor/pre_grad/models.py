"""Small graphs for the Pre-grad chapter. Change these models for the exercises."""
import torch
from torch import nn
from torch.nn import functional as F


class SplitRoundtrip(nn.Module):
    def __init__(self, order=(0, 1, 2), keep_first=False):
        super().__init__()
        self.order = order
        self.keep_first = keep_first

    def forward(self, x):
        a, b, c = x.split(4, dim=-1)
        pieces = (a, b, c)
        joined = torch.cat([pieces[i] for i in self.order], dim=-1)
        result = joined + 1
        return (result, pieces[0] * 2) if self.keep_first else result


class NestedSplits(nn.Module):
    def forward(self, x):
        a, b = torch.split(x, [8, 4], dim=1)
        p, q = torch.split(a, [4, 4], dim=1)
        return p + q, b + 1


class ConvBN(nn.Module):
    def __init__(self, keep_conv=False, channels=8, track_running_stats=True):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn = nn.BatchNorm2d(channels, track_running_stats=track_running_stats)
        self.keep_conv = keep_conv
        with torch.no_grad():
            if self.bn.running_mean is not None:
                self.bn.running_mean.copy_(torch.linspace(-1, 1, channels))
                self.bn.running_var.copy_(torch.linspace(0.5, 1.5, channels))
            self.bn.weight.copy_(torch.linspace(0.8, 1.2, channels))
            self.bn.bias.fill_(0.2)

    def forward(self, x):
        z = self.conv(x)
        y = self.bn(z)
        return (y, z) if self.keep_conv else y


class LinearBranches(nn.Module):
    def __init__(self, widths=(16, 16, 16), k=8, shared_input=False):
        super().__init__()
        self.weights = nn.ParameterList([
            nn.Parameter(torch.randn(n, k) / k**0.5) for n in widths
        ])
        self.shared_input = shared_input

    def forward(self, xs):
        shared = xs[0] if self.shared_input else None
        return tuple(F.linear(shared if self.shared_input else xs[i], w)
                     for i, w in enumerate(self.weights))


class DependentLinears(nn.Module):
    def __init__(self):
        super().__init__()
        self.w1 = nn.Parameter(torch.randn(8, 8) / 8**0.5)
        self.w2 = nn.Parameter(torch.randn(8, 8) / 8**0.5)

    def forward(self, x):
        a = F.linear(x, self.w1)
        b = F.linear(a, self.w2)
        return a, b
