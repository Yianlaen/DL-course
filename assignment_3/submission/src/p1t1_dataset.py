import numpy as np
from torch.utils.data import Dataset


class PalindromeDataset(Dataset):
    def __init__(self, input_length, total_len, one_hot=False, seed=None):
        self.input_length = input_length
        self.seq_length = input_length + 1
        self.one_hot = one_hot
        self.half_length = (self.seq_length + 1) // 2
        max_num = 10 ** self.half_length
        self.total_len = min(total_len, max_num)
        self.data = np.random.default_rng(seed).choice(max_num, self.total_len, replace=False)
        self.mapping = (np.eye(10) if one_hot else np.arange(10)[:, None]).astype(np.float32)

    def __len__(self):
        return self.total_len

    def generate_palindrome(self, data):
        digits = str(data).zfill(self.half_length)
        left = np.array([int(digit) for digit in digits])
        right = left[::-1] if self.seq_length % 2 == 0 else left[-2::-1]
        return np.concatenate((left, right))

    def __getitem__(self, idx):
        digits = self.generate_palindrome(self.data[idx])
        return self.mapping[digits[:-1]], int(digits[-1])
