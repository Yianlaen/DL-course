"""The supplied palindrome generator, vectorized for mini-batch experiments."""

import sys

import torch
from torch.utils.data import Dataset


class PalindromeDataset(Dataset):
    def __init__(self, seq_length, seed=42):
        self.seq_length = seq_length  # Includes the held-out last digit.
        self.generator = torch.Generator().manual_seed(seed)

    def __len__(self):
        return sys.maxsize

    def batch(self, size):
        left = torch.randint(10, (size, (self.seq_length + 1) // 2), generator=self.generator)
        right = left if self.seq_length % 2 == 0 else left[:, :-1]
        palindrome = torch.cat((left, right.flip(1)), 1)
        inputs = torch.nn.functional.one_hot(palindrome[:, :-1], num_classes=10).float()
        return inputs, palindrome[:, -1]

    def __getitem__(self, index):
        inputs, targets = self.batch(1)
        return inputs[0], targets[0]
