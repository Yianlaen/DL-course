# Assignment 3

## Setup

Run the commands from the directory containing this README.

```bash
python -m pip install numpy==2.5.2 torch==2.14.1 torchvision==0.29.1 matplotlib==3.11.2
```

## 1.1 Manual LSTM

For the visible digits of the palindrome 72427, the model returns one row of ten logits.

```bash
python - <<'PY'
import torch
from src.p1t1_lstm import LSTM

model = LSTM(seq_length=4, input_dim=1, hidden_dim=128, output_dim=10)
digits = torch.tensor([7, 2, 4, 2], dtype=torch.float32).view(1, 4, 1)
print(model(digits).shape)  # torch.Size([1, 10])
PY
```

## 1.2 Palindrome prediction

Reproduce the scalar-input LSTM at length 5 and the one-hot LSTM/RNN comparison
at lengths 5, 10, and 20.

```bash
python src/p1t2_train.py
```

The script runs seeds 42, 43, and 44. It prints mean validation accuracy and
sample standard deviation and writes final-epoch results for each seed to
`assets/p1t2_results.csv`. In the CSV, accuracy is a fraction between 0 and 1.

To reproduce the one-hot comparisons at smaller hidden widths, run

```bash
python src/p1t2_train.py --num_hidden 64
python src/p1t2_train.py --num_hidden 32
```

Each command saves its per-seed results to `assets/p1t2_results_h64.csv`
or `assets/p1t2_results_h32.csv`, respectively.

For a single LSTM run with per-epoch metrics, pass the number of visible digits
(`--input_length`). A full palindrome of length 5 uses four visible digits.

```bash
python src/p1t1_train.py --input_length 4 --seed 42
```

## 2.1 MNIST GAN

```bash
python src/p2t1_my_gan.py --n_epochs 75 --seed 42 --save_epochs 25 50 --run_name p2t1_gan_75
python src/shared_plot_gan.py --run_name p2t1_gan_75
```

The training script downloads MNIST to `data/mnist/`. To use an existing torchvision download, pass `--data_dir` with the directory containing `MNIST/raw/`. The script writes epoch losses to `assets/p2t1_gan_75_losses.csv` and generator snapshots to `checkpoints/p2t1_gan_75/`. The plotting command saves the loss curves to `assets/p2t1_gan_losses.png`.

## 2.2 Generated digits

After training the MLP GAN, generate the three sample grids for `assets/p2t2_mnist_samples.png`.

```bash
python src/p2t2_mnist_samples.py
```

## 2.3 Latent interpolation

Generate the two endpoints and seven intermediate images from the final MLP checkpoint. The script saves `assets/p2t3_latent_interpolation.png`.

```bash
python src/p2t3_latent_interpolation.py
```

## Additional GAN experiments

After running 2.1, train the residual convolutional generator and convolutional discriminator together.

```bash
python src/p2t1_residual_gan.py --n_epochs 75 --seed 42 --save_epochs 25 50 --run_name p2t1_conv_gan_75
python src/p2t1_residual_gan.py --resume_run p2t1_conv_gan_75 --n_epochs 100 --run_name p2t1_conv_gan_100
```

Both commands accept the same `--data_dir` as 2.1. The second command restores the epoch-75 models, Adam states, and random number generators. It saves the epoch-100 checkpoint in `checkpoints/p2t1_conv_gan_100/` and the complete 100-epoch loss history in `assets/p2t1_conv_gan_100_losses.csv`.

Generate the training curves, matched sample grids, and interpolations for both GANs in `assets/`.

```bash
python src/p2_extra_gan_comparison.py
```
