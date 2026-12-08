import argparse

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split

from p1t1_dataset import PalindromeDataset
from p1t1_lstm import LSTM
from p1t1_utils import AverageMeter, accuracy


def train(model, data_loader, optimizer, criterion, device, config):
    model.train()
    losses, accuracies = AverageMeter("Loss"), AverageMeter("Accuracy")
    for inputs, targets in data_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = criterion(logits, targets)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.max_norm)
        optimizer.step()
        losses.update(loss.item(), len(targets))
        accuracies.update(accuracy(logits, targets), len(targets))
    return losses.avg, accuracies.avg


@torch.no_grad()
def evaluate(model, data_loader, criterion, device, config):
    model.eval()
    losses, accuracies = AverageMeter("Loss"), AverageMeter("Accuracy")
    for inputs, targets in data_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        logits = model(inputs)
        losses.update(criterion(logits, targets).item(), len(targets))
        accuracies.update(accuracy(logits, targets), len(targets))
    return losses.avg, accuracies.avg


def main(config, model_class=LSTM, *, verbose=True):
    torch.manual_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model_class(config.input_length, config.input_dim, config.num_hidden, config.num_classes)
    model.to(device)

    dataset = PalindromeDataset(config.input_length, config.data_size,
                                one_hot=config.input_dim == 10, seed=config.seed)
    n_train = int(len(dataset) * config.portion_train)
    if not 0 < n_train < len(dataset):
        raise ValueError("Both training and validation need at least one palindrome")
    train_set, val_set = random_split(dataset, [n_train, len(dataset) - n_train],
                                      generator=torch.Generator().manual_seed(config.seed))
    train_loader = DataLoader(train_set, batch_size=config.batch_size, shuffle=True,
                              generator=torch.Generator().manual_seed(config.seed + 1))
    val_loader = DataLoader(val_set, batch_size=config.batch_size)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.RMSprop(model.parameters(), lr=config.learning_rate)

    if verbose:
        print(f"T={config.input_length + 1}  train={n_train}  val={len(val_set)}  device={device}")
    for epoch in range(1, config.max_epoch + 1):
        train_loss, train_acc = train(model, train_loader, optimizer, criterion, device, config)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device, config)
        if verbose:
            print(f"Epoch {epoch:3d}  train CE {train_loss:.4f}  acc {train_acc:.2%}"
                  f"  val CE {val_loss:.4f}  acc {val_acc:.2%}")
    if config.max_epoch > 0:
        return val_loss, val_acc


def training_parser():
    parser = argparse.ArgumentParser(description="Predict the final palindrome digit with a manual LSTM.")
    parser.add_argument("--input_length", type=int, default=19, help="Number of visible digits (T - 1)")
    parser.add_argument("--input_dim", type=int, choices=(1, 10), default=1, help="1 for scalar digits, 10 for one-hot")
    parser.add_argument("--num_classes", type=int, default=10)
    parser.add_argument("--num_hidden", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--max_epoch", type=int, default=100)
    parser.add_argument("--max_norm", type=float, default=10.0)
    parser.add_argument("--data_size", type=int, default=100000)
    parser.add_argument("--portion_train", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    return parser


if __name__ == "__main__":
    main(training_parser().parse_args())
