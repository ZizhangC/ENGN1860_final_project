"""Simple fully-connected MLP for 1-D function regression.

No training logic, loss functions, or data loading here.
"""

import torch
import torch.nn as nn


_ACTIVATIONS = {
    'tanh': nn.Tanh,
    'relu': nn.ReLU,
    'gelu': nn.GELU,
    'silu': nn.SiLU,
}


class MLP(nn.Module):
    def __init__(self, in_dim=1, out_dim=1, hidden_sizes=(64, 64, 64), activation='tanh'):
        super().__init__()
        act_cls = _ACTIVATIONS[activation]
        layers = []
        prev = in_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(prev, h))
            layers.append(act_cls())
            prev = h
        layers.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)
