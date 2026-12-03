# -*- coding: utf-8 -*-
"""Task 5 (real-world): task-4 rescaled model configs + wrapped-DON FDON.

lookback=48, horizon=48, label_len=16 (TSL decoder concept, unused by
FDON / seq2seq). Univariate (single target column).

Model configs match task 4 (Lorenz) rescaled ~58K budget:
  FDON          wrapped-DON (Embedding 12x4 -> Fastformer -> residual ->
                in_fnn -> DeepONet[branch 48-128-128 / trunk 1-128-128] -> out_fnn)
  LSTM          hidden=128, layers=1
  GRU           hidden=128, layers=1
  TCN           channels (64,64,64)
  NBEATS        hidden=(64,64), theta=108, basis=108
  iTransformer  d_model=48, e_layers=3, d_ff=88
  TimeXer       d_model=48, e_layers=2, d_ff=64
  TimesNet      default d_model=16, d_ff=32 (590K params)
"""
import os
import sys
import torch
import torch.nn as nn

sys.path.insert(0, r"F:\PythonProject_DON")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from Fastformer import Fastformer  # noqa: E402
import models_real as MR  # noqa: E402  (reuse Embedding/Unfolding/FNN/seq2seq)

TSL_ROOT = r"F:\PythonProject_DON\case2_compare\tslib\Time-Series-Library"
if TSL_ROOT not in sys.path:
    sys.path.insert(0, TSL_ROOT)

LOOKBACK = 48
HORIZON = 48
LABEL_LEN = 16
DIM_EMB = 12
DIM_DELAY = 4


# ---------------- wrapped DeepONet head (with in/out FNN) ----------------
class DeepONetWrapped(nn.Module):
    def __init__(self, branch_sizes, trunk_sizes, in_fnn=None, out_fnn=None,
                 activation=nn.functional.relu):
        super().__init__()
        self.activation = activation
        self.in_fnn = None
        if in_fnn:
            self.in_fnn = MR.FNN([branch_sizes[0]] + list(in_fnn) + [branch_sizes[0]],
                                 activation)
        self.branch = MR.FNN(branch_sizes, activation)
        self.trunk = MR.FNN(trunk_sizes, activation)
        self.b = nn.Parameter(torch.tensor(0.0))
        self.out_fnn = None
        if out_fnn:
            self.out_fnn = MR.FNN([HORIZON] + list(out_fnn) + [HORIZON], activation)

    def forward(self, x_func, x_loc):
        if self.in_fnn is not None:
            x_func = self.in_fnn(x_func)
        b_out = self.branch(x_func)                 # (B, p)
        t_out = self.activation(self.trunk(x_loc))  # (n, p)
        y = torch.einsum("bi,ni->bn", b_out, t_out) + self.b
        if self.out_fnn is not None:
            y = self.out_fnn(y)
        return y


class FastDeepONetWrapped(nn.Module):
    def __init__(self, dim_emb=DIM_EMB, dim_delay=DIM_DELAY,
                 lb=(128, 128), lt=(128, 128), in_fnn=(128,), out_fnn=(128,),
                 activation=nn.functional.relu):
        super().__init__()
        self.dim_emb = dim_emb
        self.dim_delay = dim_delay
        self.fastlayer = Fastformer(dim=dim_emb, decode_dim=dim_emb)
        self.donlayer = DeepONetWrapped(
            branch_sizes=[dim_emb * dim_delay] + list(lb),   # [48,128,128]
            trunk_sizes=[1] + list(lt),                       # [1,128,128]
            in_fnn=in_fnn, out_fnn=out_fnn, activation=activation)

    def forward(self, inputs):
        x_ori = inputs[0]   # (B, 48)
        x_loc = inputs[1]   # (48, 1)
        x_emb_o = MR.Embedding(x_ori, self.dim_delay, self.dim_emb).doemb().to(torch.float32)
        mask = torch.ones(1, self.dim_emb).bool().to(x_ori.device)
        x_att = self.fastlayer(x_emb_o, mask)
        dx = MR.Unfolding(x_att).dounf()   # (B, 48)
        x_don_in_vec = dx + x_ori                    # residual
        x_don_in_loc = x_loc.to(torch.float32)
        return self.donlayer(x_don_in_vec, x_don_in_loc)


# ---------------- TSL args (task-4 style) ----------------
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
    a.label_len = LABEL_LEN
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
    a.embed = 'fixed'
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
    args = _make_tsl_args()
    if name == 'TimeXer':
        args.features = 'M'
        args.d_model = 48
        args.e_layers = 2
        args.d_ff = 64
    elif name == 'iTransformer':
        args.d_model = 48
        args.e_layers = 3
        args.d_ff = 88
    # TimesNet: keep default d_model=16 -> 590K params
    return {'TimesNet': TimesNet, 'TimeXer': TimeXer,
            'iTransformer': iTransformer}[name].Model(args).float()


# ---------------- build_model (task-4 rescaled configs) ----------------
def build_model(name):
    if name == 'FDON':
        return FastDeepONetWrapped(DIM_EMB, DIM_DELAY, (128, 128), (128, 128),
                                   (128,), (128,))
    if name == 'LSTM':
        return MR.LSTMSeq2Seq(hidden_size=128, num_layers=1, horizon=HORIZON)
    if name == 'GRU':
        return MR.GRUSeq2Seq(hidden_size=128, num_layers=1, horizon=HORIZON)
    if name == 'TCN':
        return MR.TCNSeq2Seq(num_channels=(64, 64, 64), horizon=HORIZON)
    if name == 'NBEATS':
        return MR.NBEATS(look_back=LOOKBACK, forecast_horizon=HORIZON,
                         hidden_units=(64, 64), num_blocks_per_stack=1,
                         theta_size=108, basis_dim=108)
    if name in ('TimesNet', 'TimeXer', 'iTransformer'):
        return _tsl_model(name)
    raise ValueError(name)


# ---------------- unified forward (returns (B, HORIZON, 1)) ----------------
def forward_model(model, name, x, x_loc=None):
    if name == 'FDON':
        return model((x.squeeze(-1), x_loc)).unsqueeze(-1)
    if name in ('TimesNet', 'TimeXer', 'iTransformer'):
        B = x.shape[0]
        dev = x.device
        dec_inp = torch.zeros(B, HORIZON, 1, device=dev)
        dec_inp = torch.cat([x[:, :LABEL_LEN, :], dec_inp], dim=1)
        return model(x, None, dec_inp, None)
    return model(x)


if __name__ == '__main__':
    for name in ['FDON', 'LSTM', 'GRU', 'TCN', 'NBEATS',
                 'TimesNet', 'TimeXer', 'iTransformer']:
        m = build_model(name)
        n = sum(p.numel() for p in m.parameters())
        print(f'{name:12s} params={n:>10,d}')
