import torch
import torch.nn as nn

class LinearRegressionModel(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.weights = nn.Parameter(torch.randn(in_features, 1))
        self.bias = nn.Parameter(torch.randn(1))

    def forward(self, x):
        return x @ self.weights + self.bias
