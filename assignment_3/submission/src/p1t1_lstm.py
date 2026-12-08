import torch
from torch import nn


class LSTM(nn.Module):
    def __init__(self, seq_length, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.seq_length = seq_length
        self.hidden_dim = hidden_dim
        self.input = nn.Linear(input_dim, 4 * hidden_dim)
        self.recurrent = nn.Linear(hidden_dim, 4 * hidden_dim, bias=False)
        self.output = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        """Map a batch of digit sequences [batch, time, features] to final logits."""
        if x.ndim != 3 or x.size(1) != self.seq_length:
            raise ValueError(f"Expected [batch, {self.seq_length}, features]")
        h = x.new_zeros(x.size(0), self.hidden_dim)
        c = torch.zeros_like(h)
        for projected_input in self.input(x).unbind(dim=1):
            g, i, f, o = (projected_input + self.recurrent(h)).chunk(4, dim=-1)
            c = g.tanh() * i.sigmoid() + c * f.sigmoid()
            h = c.tanh() * o.sigmoid()
        return self.output(h)
