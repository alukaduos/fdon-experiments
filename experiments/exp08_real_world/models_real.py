"""Task 2: model definitions for the real-world efficiency comparison.

8 models:
  FDON (delay-embedding -> Fastformer -> DeepONet, 12x4=48)
  LSTM / GRU / TCN / NBEATS (seq2seq baselines, horizon=48)
  TimesNet / TimeXer / iTransformer (from Time-Series-Library, reused as classes)

TSL models use embed='fixed' (positional encoding) so x_mark can be ignored;
this keeps the unified loader as the single data source for a fair comparison.
"""
import os
import sys
import torch
import torch.nn as nn

import numpy as np

sys.path.insert(0, r"F:\PythonProject_DON")
from Fastformer import Fastformer  # noqa: E402

TSL_ROOT = r"F:\PythonProject_DON\case2_compare\tslib\Time-Series-Library"
sys.path.insert(0, TSL_ROOT)

LOOKBACK = 48
HORIZON = 48
DIM_EMB = 12
DIM_DELAY = 4  # DIM_EMB * DIM_DELAY == LOOKBACK == 48


# ---------------- FDON building blocks (from paper main_Lorenz_36.py) ----------------
class Embedding:
    def __init__(self, data, dim_emb, dim_delay):
        self.data = data
        self.dim_emb = dim_emb
        self.dim_delay = dim_delay

    def doemb(self):
        return torch.reshape(self.data, (-1, self.dim_delay, self.dim_emb)).transpose(1, 2)


class Unfolding:
    def __init__(self, data):
        self.data = data

    def dounf(self):
        return torch.flatten(self.data.transpose(1, 2), 1, -1)


class FNN(nn.Module):
    def __init__(self, layer_sizes, activation):
        super().__init__()
        self.activation = activation
        self.linears = nn.ModuleList()
        for i in range(1, len(layer_sizes)):
            self.linears.append(nn.Linear(layer_sizes[i - 1], layer_sizes[i]))

    def forward(self, inputs):
        x = inputs
        for j, linear in enumerate(self.linears[:-1]):
            x = self.activation(linear(x))
        x = self.linears[-1](x)
        return x


class DeepONet(nn.Module):
    def __init__(self, layer_sizes_branch, layer_sizes_trunk, activation=None, bias=True, unstacked=True):
        super().__init__()
        self.activation = activation
        self.bias = bias
        self.unstacked = unstacked
        if layer_sizes_branch[-1] != layer_sizes_trunk[-1]:
            raise ValueError("branch/trunk output dim must match")
        self.p = layer_sizes_branch[-1]
        self.branch = FNN(layer_sizes_branch, self.activation)
        self.trunk = FNN(layer_sizes_trunk, self.activation)
        self.b = torch.nn.Parameter(torch.tensor(0.0)) if bias else None

    def forward(self, inputs):
        x_func, x_loc = inputs
        branch_out = self.branch(x_func)
        trunk_out = self.activation(self.trunk(x_loc))
        y = torch.einsum("bi,ni->bn", branch_out, trunk_out)
        if self.bias:
            y = y + self.b
        return y


class FastDeepONet(nn.Module):
    def __init__(self, att_dim_emb, att_dim_delay, lb_l, lb_r, lt_l, lt_r, activation):
        super().__init__()
        self.att_dim_emb = att_dim_emb
        self.att_dim_delay = att_dim_delay
        self.fastlayer = Fastformer(dim=att_dim_emb, decode_dim=att_dim_emb)
        self.donlayer = DeepONet(
            layer_sizes_branch=[att_dim_emb * att_dim_delay, lb_l, lb_r],
            layer_sizes_trunk=[1, lt_l, lt_r],
            activation=nn.functional.relu)

    def forward(self, inputs):
        x_ori = inputs[0]
        x_loc = inputs[1]
        x_emb_o = Embedding(x_ori, self.att_dim_delay, self.att_dim_emb).doemb().to(torch.float32)
        mask = torch.ones(1, self.att_dim_emb).bool().to(x_ori.device)
        x_att = self.fastlayer(x_emb_o, mask)
        dx = Unfolding(x_att.squeeze()).dounf()
        x_don_in_vec = dx + x_ori
        x_don_in_loc = x_loc.to(torch.float32)
        return self.donlayer((x_don_in_vec, x_don_in_loc))


# ---------------- Seq2Seq baselines ----------------
class LSTMSeq2Seq(nn.Module):
    def __init__(self, hidden_size=128, num_layers=2, horizon=HORIZON):
        super().__init__()
        self.horizon = horizon
        self.encoder = nn.LSTM(1, hidden_size, num_layers, batch_first=True)
        self.decoder = nn.LSTM(1, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        _, (h, c) = self.encoder(x)
        dec_in = x[:, -1:, :]
        outs = []
        for _ in range(self.horizon):
            dec_out, (h, c) = self.decoder(dec_in, (h, c))
            o = self.fc(dec_out)
            outs.append(o)
            dec_in = o
        return torch.cat(outs, dim=1)


class GRUSeq2Seq(nn.Module):
    def __init__(self, hidden_size=32, num_layers=1, horizon=HORIZON):
        super().__init__()
        self.horizon = horizon
        self.encoder = nn.GRU(1, hidden_size, num_layers, batch_first=True)
        self.decoder = nn.GRU(1, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        _, h = self.encoder(x)
        dec_in = x[:, -1:, :]
        outs = []
        for _ in range(self.horizon):
            dec_out, h = self.decoder(dec_in, h)
            o = self.fc(dec_out)
            outs.append(o)
            dec_in = o
        return torch.cat(outs, dim=1)


class CausalConv1d(nn.Conv1d):
    def __init__(self, in_ch, out_ch, kernel, dilation=1, **kw):
        pad = (kernel - 1) * dilation
        super().__init__(in_ch, out_ch, kernel, padding=pad, dilation=dilation, **kw)

    def forward(self, x):
        return super().forward(x)[:, :, :-self.padding[0]]


class TCNBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, dilation, dropout=0.2):
        super().__init__()
        self.conv1 = CausalConv1d(in_ch, out_ch, kernel_size, dilation=dilation)
        self.conv2 = CausalConv1d(out_ch, out_ch, kernel_size, dilation=dilation)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.downsample = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        residual = self.downsample(x)
        out = self.relu(self.conv1(x))
        out = self.dropout(out)
        out = self.conv2(out)
        return self.relu(out + residual)


class TCNSeq2Seq(nn.Module):
    def __init__(self, num_channels=(64, 64, 64), kernel_size=3, horizon=HORIZON, dropout=0.2):
        super().__init__()
        layers = []
        in_ch = 1
        dilation = 1
        for out_ch in num_channels:
            layers.append(TCNBlock(in_ch, out_ch, kernel_size, dilation, dropout))
            in_ch = out_ch
            dilation *= 2
        self.tcn = nn.Sequential(*layers)
        self.fc = nn.Conv1d(num_channels[-1], horizon, 1)

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.tcn(x)
        x = torch.mean(x, dim=2, keepdim=True)
        out = self.fc(x).squeeze(-1)
        return out.unsqueeze(-1)


class NBeatsBlock(nn.Module):
    def __init__(self, input_size, theta_size, basis_dim, layers, dropout=0.0):
        super().__init__()
        layer_list = []
        last = input_size
        for l in layers:
            layer_list += [nn.Linear(last, l), nn.ReLU(), nn.Dropout(dropout)]
            last = l
        layer_list.append(nn.Linear(last, theta_size))
        self.backbone = nn.Sequential(*layer_list)
        self.backcast_basis = nn.Linear(basis_dim, input_size)
        self.forecast_basis = nn.Linear(basis_dim, basis_dim)

    def forward(self, x):
        x = x.squeeze(-1)
        theta = self.backbone(x)
        backcast = self.backcast_basis(theta)
        forecast = self.forecast_basis(theta)
        return backcast.unsqueeze(-1), forecast.unsqueeze(-1)


class NBEATS(nn.Module):
    def __init__(self, look_back=LOOKBACK, forecast_horizon=HORIZON,
                 hidden_units=(32, 32), num_blocks_per_stack=1,
                 theta_size=64, basis_dim=64, dropout=0.1):
        super().__init__()
        self.look_back = look_back
        self.forecast_horizon = forecast_horizon
        self.basis_dim = basis_dim
        self.stacks = nn.ModuleList()
        for _ in ("generic", "generic"):
            stack = nn.ModuleList()
            for _ in range(num_blocks_per_stack):
                stack.append(NBeatsBlock(look_back, theta_size, basis_dim, hidden_units, dropout))
            self.stacks.append(stack)

    def forward(self, x):
        batch_size = x.size(0)
        x_reshaped = x.squeeze(-1)
        forecast = torch.zeros(batch_size, self.forecast_horizon, device=x.device)
        backcast = x_reshaped
        for stack in self.stacks:
            stack_forecast = torch.zeros(batch_size, self.forecast_horizon, device=x.device)
            stack_backcast = backcast
            for block in stack:
                block_backcast, block_forecast = block(x)
                block_backcast = block_backcast.squeeze(-1)
                block_forecast = block_forecast.squeeze(-1)
                stack_backcast = stack_backcast - block_backcast
                stack_forecast = stack_forecast + block_forecast[:, :self.forecast_horizon]
                x = stack_backcast.unsqueeze(-1)
            forecast = forecast + stack_forecast
            backcast = stack_backcast
        return forecast.unsqueeze(-1)


# ---------------- TSL large models (reused as classes) ----------------
def _make_tsl_args():
    import argparse
    a = argparse.Namespace()
    a.task_name = 'long_term_forecast'
    a.model_id = 'real'
    a.data = 'custom'
    a.features = 'S'
    a.target = 'OT'
    a.freq = 'h'
    a.seq_len = 48
    a.label_len = 24
    a.pred_len = 48
    a.enc_in = 1
    a.dec_in = 1
    a.c_out = 1
    a.d_model = 16
    a.n_heads = 8
    a.e_layers = 2
    a.d_layers = 1
    a.d_ff = 32
    a.moving_avg = 25
    a.factor = 1
    a.distil = True
    a.dropout = 0.1
    a.embed = 'fixed'          # positional encoding -> x_mark ignored
    a.activation = 'gelu'
    a.channel_independence = 1
    a.decomp_method = 'moving_avg'
    a.use_norm = 1
    a.down_sampling_layers = 0
    a.down_sampling_window = 1
    a.down_sampling_method = None
    a.seg_len = 48
    a.top_k = 5
    a.num_kernels = 6
    a.expand = 2
    a.d_conv = 4
    a.patch_len = 16
    a.p_hidden_dims = [128, 128]
    a.p_hidden_layers = 2
    a.output_attention = False
    a.use_gpu = True
    a.gpu = 0
    a.gpu_type = 'cuda'
    a.use_multi_gpu = False
    a.devices = '0'
    a.loss = 'MSE'
    a.lradj = 'type1'
    a.learning_rate = 0.001
    a.train_epochs = 300
    a.batch_size = 32
    a.patience = 20
    a.num_workers = 0
    a.use_amp = False
    a.inverse = False
    a.seasonal_patterns = 'Monthly'
    a.use_dtw = False
    return a


def _tsl_model(name):
    from models import TimesNet, TimeXer, iTransformer
    d = {'TimesNet': TimesNet, 'TimeXer': TimeXer, 'iTransformer': iTransformer}
    args = _make_tsl_args()
    if name == 'TimeXer':
        # TimeXer's forecast() treats x_enc[:, :, :-1] as exogenous and needs >=2
        # channels; use the multi-branch (forecast_multi) which handles univariate.
        args.features = 'M'
    return d[name].Model(args).float()


def build_model(name):
    if name == 'FDON':
        return FastDeepONet(DIM_EMB, DIM_DELAY, 128, 128, 128, 128, nn.functional.relu)
    if name == 'LSTM':
        return LSTMSeq2Seq()
    if name == 'GRU':
        return GRUSeq2Seq()
    if name == 'TCN':
        return TCNSeq2Seq()
    if name == 'NBEATS':
        return NBEATS()
    if name in ('TimesNet', 'TimeXer', 'iTransformer'):
        return _tsl_model(name)
    raise ValueError(name)


# ---------------- unified forward for all models ----------------
def forward_model(model, name, x, x_loc=None):
    """x: (B, LOOKBACK, 1) float tensor on device; returns (B, HORIZON, 1)."""
    if name == 'FDON':
        xo = x.squeeze(-1)  # (B, LOOKBACK)
        return model((xo, x_loc)).unsqueeze(-1)
    if name in ('TimesNet', 'TimeXer', 'iTransformer'):
        B = x.shape[0]
        dev = x.device
        label_len = 24
        dec_inp = torch.zeros(B, 48, 1, device=dev)
        dec_inp = torch.cat([x[:, :label_len, :], dec_inp], dim=1)
        return model(x, None, dec_inp, None)
    # seq2seq baselines
    return model(x)


if __name__ == '__main__':
    dev = 'cpu'
    for name in ['FDON', 'LSTM', 'GRU', 'TCN', 'NBEATS', 'TimesNet', 'TimeXer', 'iTransformer']:
        m = build_model(name)
        n_params = sum(p.numel() for p in m.parameters())
        print(f'{name:12s} params={n_params:>10,d}')
