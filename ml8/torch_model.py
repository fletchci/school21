import torch
from torch import nn


class TorchMLP(nn.Module):
    def __init__(self, n_features, n_hidden=100):
        super().__init__()

        self.fc1 = nn.Linear(n_features, n_hidden)
        self.fc2 = nn.Linear(n_hidden, 1)

    def forward(self, X):
        Z1 = self.fc1(X)
        H = torch.sigmoid(Z1)
        Z2 = self.fc2(H)
        return Z2
