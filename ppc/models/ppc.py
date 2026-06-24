import torch
import torch.nn as nn
import torch.nn.functional as F


class StructurePredictionNetwork(nn.Module):
    def __init__(self, in_channels, reduction=16, scale_min=0.5, scale_max=2.0):
        super(StructurePredictionNetwork, self).__init__()
        self.scale_min = scale_min
        self.scale_max = scale_max
        mid_channels = max(1, in_channels // reduction)
        self.conv_reduce = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(mid_channels)
        self.conv_scale = nn.Conv2d(mid_channels, 2, kernel_size=1, bias=True)
        nn.init.constant_(self.conv_scale.weight, 0.0)
        nn.init.constant_(self.conv_scale.bias, 0.0)

    def forward(self, x):
        B, C, H, W = x.shape
        y = F.relu(self.bn(self.conv_reduce(x)))
        y = torch.tanh(self.conv_scale(y))
        y = (y + 1.0) * 0.5 * (self.scale_max - self.scale_min) + self.scale_min
        sv = y[:, 0:1, :, :]
        sh = y[:, 1:2, :, :]
        return sv, sh


class ScaleAdaptiveSampling(nn.Module):
    def __init__(self, k_min=3, k_max=7):
        super(ScaleAdaptiveSampling, self).__init__()
        self.k_min = k_min
        self.k_max = k_max

    def forward(self, sv, sh):
        s_v = sv.mean(dim=[2, 3])
        s_h = sh.mean(dim=[2, 3])
        k_v = self._scale_to_k(s_v)
        k_h = self._scale_to_k(s_h)
        return k_v, k_h

    def _scale_to_k(self, s):
        k = torch.round(s * 3.0)
        k = k.clamp(self.k_min, self.k_max)
        k = k.long()
        k = k - ((k % 2) == 0).long()
        return k


def structured_feature_aggregation(fin, sv, sh, kv, kh, weight):
    B, C_in, H, W = fin.shape
    C_out = weight.shape[0]
    if isinstance(kv, torch.Tensor):
        if kv.numel() == 1:
            kv_int = int(kv.item())
        else:
            kv_int = int(kv.float().mean().item())
    else:
        kv_int = int(kv)
    if isinstance(kh, torch.Tensor):
        if kh.numel() == 1:
            kh_int = int(kh.item())
        else:
            kh_int = int(kh.float().mean().item())
    else:
        kh_int = int(kh)
    kv_int = max(3, kv_int)
    kh_int = max(3, kh_int)
    kv_int = kv_int if kv_int % 2 == 1 else kv_int + 1
    kh_int = kh_int if kh_int % 2 == 1 else kh_int + 1
    w_use = weight[:, :, :kv_int, :kh_int]
    gy = torch.linspace(-(kv_int // 2), kv_int // 2, kv_int, device=fin.device, dtype=fin.dtype)
    gx = torch.linspace(-(kh_int // 2), kh_int // 2, kh_int, device=fin.device, dtype=fin.dtype)
    gy_grid, gx_grid = torch.meshgrid(gy, gx, indexing='ij')
    g_base = torch.stack([gx_grid, gy_grid], dim=-1).view(1, kv_int * kh_int, 2)
    g_base = g_base.expand(B, kv_int * kh_int, 2)
    sh_sample = F.interpolate(sh, size=(H, W), mode='bilinear', align_corners=True)
    sv_sample = F.interpolate(sv, size=(H, W), mode='bilinear', align_corners=True)
    sh_sample = sh_sample[:, 0, :, :]
    sv_sample = sv_sample[:, 0, :, :]
    x_base = torch.arange(W, device=fin.device, dtype=fin.dtype).view(1, 1, W)
    y_base = torch.arange(H, device=fin.device, dtype=fin.dtype).view(1, H, 1)
    out = fin.new_zeros(B, C_out, H, W)
    for idx in range(kv_int * kh_int):
        i = idx // kh_int
        j = idx % kh_int
        dx = g_base[:, idx, 0:1]
        dy = g_base[:, idx, 1:2]
        grid_x = (x_base + dx.view(B, 1, 1) * sh_sample) * 2.0 / (W - 1) - 1.0
        grid_y = (y_base + dy.view(B, 1, 1) * sv_sample) * 2.0 / (H - 1) - 1.0
        grid = torch.stack([grid_x.expand(B, H, W), grid_y.expand(B, H, W)], dim=-1)
        sampled = F.grid_sample(fin, grid, mode='bilinear', padding_mode='zeros', align_corners=True)
        contrib = (sampled.unsqueeze(1) * w_use[:, :, i:i+1, j:j+1].unsqueeze(-1).unsqueeze(-1)).sum(dim=2)
        out = out + contrib
    return out


class PosePerceptiveConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, reduction=16, scale_min=0.5, scale_max=2.0, k_min=3, k_max=7):
        super(PosePerceptiveConv2d, self).__init__()
        self.spn = StructurePredictionNetwork(in_channels, reduction, scale_min, scale_max)
        self.sas = ScaleAdaptiveSampling(k_min, k_max)
        self.k_max = k_max
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, k_max, k_max))
        self.bias = nn.Parameter(torch.zeros(out_channels))
        nn.init.kaiming_normal_(self.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, x):
        sv, sh = self.spn(x)
        kv, kh = self.sas(sv, sh)
        out = structured_feature_aggregation(x, sv, sh, kv, kh, self.weight)
        out = out + self.bias.view(1, -1, 1, 1)
        return out
