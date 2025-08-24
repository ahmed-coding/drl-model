
import torch
import torch.nn as nn
from .noisy import NoisyLinear

def mlp_state_dim(window, feats=5):
    return window * feats

class MLPBody(nn.Module):
    def __init__(self, in_dim, hidden=256, noisy=False):
        super().__init__()
        Linear = NoisyLinear if noisy else nn.Linear
        self.net = nn.Sequential(
            Linear(in_dim, hidden), nn.ReLU(),
            Linear(hidden, hidden), nn.ReLU(),
        )
    def forward(self, x): return self.net(x)

class CNN1DBody(nn.Module):
    def __init__(self, in_channels=5, seq_len=32, noisy=False):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, 32, 5, padding=2), nn.ReLU(),
            nn.Conv1d(32, 64, 5, padding=2), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten()
        )
    def forward(self, x): return self.features(x)

class CNN2DBody(nn.Module):
    def __init__(self, in_channels=1, height=5, width=32, noisy=False):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1,1)),
            nn.Flatten()
        )
    def forward(self, x): return self.features(x)

class QHead(nn.Module):
    def __init__(self, body_output_dim, n_actions, dueling=False, noisy=False):
        super().__init__()
        Linear = NoisyLinear if noisy else nn.Linear
        self.dueling = dueling
        if dueling:
            self.value = nn.Sequential(Linear(body_output_dim, 128), nn.ReLU(), Linear(128, 1))
            self.adv = nn.Sequential(Linear(body_output_dim, 128), nn.ReLU(), Linear(128, n_actions))
        else:
            self.q = nn.Sequential(Linear(body_output_dim, 128), nn.ReLU(), Linear(128, n_actions))

    def forward(self, z):
        if self.dueling:
            v = self.value(z)
            a = self.adv(z)
            q = v + a - a.mean(dim=1, keepdim=True)
            return q
        else:
            return self.q(z)

class QNetwork(nn.Module):
    def __init__(self, obs_shape, n_actions, arch="mlp", window=32, dueling=False, noisy=False):
        super().__init__()
        self.arch = arch
        if arch == "mlp":
            in_dim = mlp_state_dim(window)
            self.body = MLPBody(in_dim, noisy=noisy)
            body_dim = 256
        elif arch == "cnn1d":
            self.body = CNN1DBody(in_channels=5, seq_len=window, noisy=noisy)
            body_dim = 64
        elif arch == "cnn2d":
            self.body = CNN2DBody(in_channels=1, height=5, width=window, noisy=noisy)
            body_dim = 64
        else:
            raise ValueError("Unknown arch")
        self.head = QHead(body_dim, n_actions, dueling=dueling, noisy=noisy)

    def forward(self, x):
        z = self.body(x)
        return self.head(z)
