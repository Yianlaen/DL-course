import torch


class AverageMeter:
    def __init__(self, name, fmt=":f"):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = self.sum = self.avg = 0.0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        fmt = self.fmt.removeprefix(":")
        return f"{self.name}: {self.val:{fmt}} ({self.avg:{fmt}})"


@torch.no_grad()
def accuracy(output, target):
    return (output.argmax(dim=1) == target).float().mean().item()
