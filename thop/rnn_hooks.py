# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

import torch
from torch import nn
from torch.nn.utils.rnn import PackedSequence

from thop.vision.calc_func import add_ops


def _cell_evaluations(x):
    """Return how many cell evaluations a recurrent layer's input asks for."""
    if isinstance(x, PackedSequence):
        return x.data.size(0)  # the padded rectangle is the work packing exists to avoid
    return x.size(0) if x.dim() == 2 else x.size(0) * x.size(1)  # unbatched (L, H_in) carries no batch axis


def _count_rnn_cell(input_size, hidden_size, bias=True):
    """Calculate the total operations for an RNN cell given input size, hidden size, and optional bias."""
    return hidden_size * (input_size + hidden_size + 1 + (2 if bias else 0))


def _count_gru_cell(input_size, hidden_size, bias=True):
    """Counts the total operations for a GRU cell based on input size, hidden size, and bias configuration."""
    # r, z gates (2x) + candidate n (1x) + r hadamard (1) + h' blend (3)
    gate = (hidden_size + input_size) * hidden_size + hidden_size * (3 if bias else 1)
    return gate * 3 + hidden_size * 4


def _count_lstm_cell(input_size, hidden_size, bias=True, proj_size=0):
    """Counts LSTM cell operations during inference based on input size, hidden size, and bias configuration."""
    real_hidden_size = proj_size or hidden_size  # what the recurrent matmuls read, torch's own name for it
    # 4 gates (i, f, o, g) + c' update (3) + h' = W_hr (o * tanh(c'))
    gate = (input_size + real_hidden_size) * hidden_size + hidden_size * (3 if bias else 1)
    return gate * 4 + hidden_size * (4 + proj_size)


def _count_cell(m, x, cell_fn):
    """Accumulate operations for a single recurrent cell across its batch."""
    # a cell takes one vector per batch entry, so a 1-dimensional input is a single unbatched sample
    batch = x[0].size(0) if x[0].dim() == 2 else 1
    add_ops(m, int(cell_fn(m.input_size, m.hidden_size, m.bias) * batch))


def _count_recurrent(m, x, cell_fn, proj_size=0):
    """Accumulate operations for a stacked, optionally bidirectional recurrent layer."""
    dirs = 2 if m.bidirectional else 1
    extra = (proj_size,) if proj_size else ()
    ops = cell_fn(m.input_size, m.hidden_size, m.bias, *extra)
    if m.num_layers > 1:
        stacked = (proj_size or m.hidden_size) * dirs
        ops += (m.num_layers - 1) * cell_fn(stacked, m.hidden_size, m.bias, *extra)
    add_ops(m, int(ops * dirs * _cell_evaluations(x[0])))


def count_rnn_cell(m: nn.RNNCell, x: torch.Tensor, y: torch.Tensor):
    """Counts the total RNN cell operations based on input tensor, hidden size, bias, and batch size."""
    _count_cell(m, x, _count_rnn_cell)


def count_gru_cell(m: nn.GRUCell, x: torch.Tensor, y: torch.Tensor):
    """Calculates and updates the total operations for a GRU cell in a mini-batch during inference."""
    _count_cell(m, x, _count_gru_cell)


def count_lstm_cell(m: nn.LSTMCell, x: torch.Tensor, y: torch.Tensor):
    """Counts and updates the total operations for an LSTM cell in a mini-batch during inference."""
    _count_cell(m, x, _count_lstm_cell)


def count_rnn(m: nn.RNN, x, y):
    """Calculate and update the total number of operations for each RNN cell in a given batch."""
    _count_recurrent(m, x, _count_rnn_cell)


def count_gru(m: nn.GRU, x, y):
    """Calculates total operations for a GRU layer, updating the model's operation count based on batch size."""
    _count_recurrent(m, x, _count_gru_cell)


def count_lstm(m: nn.LSTM, x, y):
    """Calculate total operations for LSTM layers, including bidirectional, updating model's total operations."""
    _count_recurrent(m, x, _count_lstm_cell, m.proj_size)
