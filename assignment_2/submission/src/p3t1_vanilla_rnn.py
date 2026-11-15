from torch import nn


class VanillaRNN(nn.Module):
    def __init__(self, seq_length, input_dim, hidden_dim, output_dim, batch_size, gated=False):
        super().__init__()
        width = hidden_dim * (2 if gated else 1)
        self.input = nn.Linear(input_dim, width)
        self.recurrent = nn.Linear(hidden_dim, width, bias=False)
        self.output = nn.Linear(hidden_dim, output_dim)
        self.activation = nn.GLU(dim=-1) if gated else nn.Tanh()

    def forward(self, x):
        h = x.new_zeros(len(x), self.recurrent.in_features)
        # Compute the input projection together; recurrence still unrolls in time.
        for projected in self.input(x).unbind(1):
            h = self.activation(projected + self.recurrent(h))
        return self.output(h)
