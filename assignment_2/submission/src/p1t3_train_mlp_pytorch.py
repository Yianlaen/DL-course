import argparse

from p2t2_train_cnn import train


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', choices=['baseline', 'dropout', 'decay', 'all'], default='baseline')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=128)
    args = parser.parse_args()
    train('mlp', args.variant, args.epochs, args.batch_size)
