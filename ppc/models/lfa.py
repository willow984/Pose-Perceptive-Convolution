import torch
import torch.nn as nn


class SimAM2d(nn.Module):
    def __init__(self, e_lambda=1e-4):
        super(SimAM2d, self).__init__()
        self.e_lambda = e_lambda
        self.activation = nn.Sigmoid()

    def forward(self, x):
        B, C, H, W = x.size()
        n = H * W - 1
        mu = x.mean(dim=[2, 3], keepdim=True)
        x_minus_mu_sq = (x - mu).pow(2)
        var = x_minus_mu_sq.sum(dim=[2, 3], keepdim=True) / n
        energy = -1.0 * (x_minus_mu_sq / (4.0 * (var + self.e_lambda)) + 0.5)
        return x * self.activation(energy)


class SimAM1d(nn.Module):
    def __init__(self, e_lambda=1e-4):
        super(SimAM1d, self).__init__()
        self.e_lambda = e_lambda
        self.activation = nn.Sigmoid()

    def forward(self, x):
        B, C, N = x.size()
        num = N - 1
        mu = x.mean(dim=2, keepdim=True)
        x_minus_mu_sq = (x - mu).pow(2)
        var = x_minus_mu_sq.sum(dim=2, keepdim=True) / num
        energy = -1.0 * (x_minus_mu_sq / (4.0 * (var + self.e_lambda)) + 0.5)
        return x * self.activation(energy)


class LFA2d(nn.Module):
    def __init__(self, e_lambda=1e-4):
        super(LFA2d, self).__init__()
        self.simam = SimAM2d(e_lambda)

    def forward(self, x):
        return self.simam(x)


class LFA1d(nn.Module):
    def __init__(self, e_lambda=1e-4):
        super(LFA1d, self).__init__()
        self.simam = SimAM1d(e_lambda)

    def forward(self, x):
        if x.dim() == 4:
            B, C, N, one = x.size()
            x_sq = x.squeeze(-1)
            y = self.simam(x_sq)
            y = y.unsqueeze(-1)
            return y
        B, C, N = x.size()
        return self.simam(x)
