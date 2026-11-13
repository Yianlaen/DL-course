# Assignment 2: PyTorch MLP, CNN, and RNN

## Preparation status and layout

The assignment brief and starter files are unpacked. Model and training TODOs
are intentionally unfinished; this is the baseline before implementation.
Assignment 1 already contains completed work and remains unchanged.

The layout follows Assignment 1: the brief is named `assignment_2.pdf`, each
starter part has a `part_N/` folder, and training scripts use a `train_` prefix.

```text
assignment_2/
  assignment_2.pdf
  README.md
  part_1/
    mlp_pytorch.py
    train_mlp_pytorch.py
  part_2/
    cnn_model.py
    train_cnn.py
  part_3/
    dataset.py
    vanilla_rnn.py
    train_rnn.py
```

| Archive path | Repository path |
| --- | --- |
| `Assignment_2.pdf` | `assignment_2.pdf` |
| `Part 1/pytorch_mlp.py` | `part_1/mlp_pytorch.py` |
| `Part 1/pytorch_train_mlp.py` | `part_1/train_mlp_pytorch.py` |
| `Part 2/cnn_model.py` | `part_2/cnn_model.py` |
| `Part 2/cnn_train.py` | `part_2/train_cnn.py` |
| `Part 3/dataset.py` | `part_3/dataset.py` |
| `Part 3/vanilla_rnn.py` | `part_3/vanilla_rnn.py` |
| `Part 3/train.py` | `part_3/train_rnn.py` |

The MLP training script's local import follows its renamed model file, and
trailing whitespace is removed. Starter logic is otherwise preserved. OS
metadata is omitted.

## How to solve it

### Part I: PyTorch MLP (30 points)

1. Implement configurable `Linear` layers with ReLU between hidden layers and
   return final logits. Complete accuracy, training, and evaluation in the
   training script. Use integer class labels with cross-entropy on logits.
2. Compare against the completed NumPy implementation in
   `../assignment_1/submission/src/`, rather than the incomplete original
   `../assignment_1/part_2/` starter. Generate the data and split once, and feed
   the identical arrays and split indices to both models.
3. Begin with Assignment 1's baseline: `make_moons(n_samples=1000, noise=0.1,
   random_state=42)`, an 800/200 split using `random_state=42`, architecture
   `2 -> 20 -> 2`, full-batch gradient descent at 0.01 for 1,500 epochs, and
   evaluation every 10 epochs. Match preprocessing, loss reduction, update
   counts, and initialization. For a stronger numerical check, copy NumPy's
   weights into PyTorch, transposing each weight matrix from
   `[in_features, out_features]` to `[out_features, in_features]`, and compare a
   forward pass and one gradient update before longer training. Use matching
   floating-point precision for this check.
4. Create a notebook showing the shared train/test points, decision boundaries,
   loss and accuracy curves, and final accuracies. Use distinct class colors
   and split markers. Additional synthetic datasets are encouraged.
5. Load CIFAR-10 with `torchvision.datasets.CIFAR10` and establish a flattened
   MLP baseline (`[B, 3, 32, 32] -> [B, 3072] -> ... -> [B, 10]`). Use a
   validation split to compare architecture, optimizer, and regularization
   choices, then report test performance. Run and explain these experiments in
   a notebook, as required by the brief.

### Part II: PyTorch CNN (30 points)

The required reduced VGG architecture is specified on pages 90–92 of
[the CNN lecture slides](../lecture/week_7_lesson_7_slides_v2.pdf#page=90).
Although the filename says Week 7 and the assignment brief refers to Week 8,
these pages explicitly describe the second assignment's CNN. The slides label
it "Part 1 CNN"; it corresponds to Part II in the assignment brief.
The deck is stored locally under `lecture/`, which is ignored by Git.

1. Follow the layer sequence below. Page 91 specifies that **every convolution
   block is `Conv2d -> BatchNorm2d -> ReLU`**. Page 92 says to use default
   PyTorch parameters whenever a setting is not specified.
2. Complete `cnn_model.py` and `train_cnn.py`, documenting every layer's
   parameters and tensor dimensions from `[B, 3, 32, 32]` to `[B, 10]` logits.
3. Use CIFAR-10, mini-batch training, Adam's default learning rate, and PyTorch's
   default convolutional and linear initialization for the required run.
   The starter's `LEARNING_RATE_DEFAULT = 1e-4` conflicts with the brief's
   instruction to use Adam's default learning rate; resolve this during
   implementation rather than silently treating the starter value as required.
4. Evaluate on the entire test set at each configured evaluation interval.
   Use `model.train()` during training and `model.eval()` with gradients
   disabled during evaluation. Plot loss and accuracy in a notebook, analyze
   overfitting, and compare against the Part I CIFAR-10 MLP using consistent
   evaluation data. Distinguish optimizer steps from complete dataset epochs.

For CIFAR-10 inputs, the complete shape progression is:

| Slide layer | Operation | Channels / features | Kernel, stride, padding | Output shape |
| --- | --- | --- | --- | --- |
| Input | RGB image batch | 3 | — | `[B, 3, 32, 32]` |
| 1 | Conv + BatchNorm + ReLU | 3 -> 64 | 3, 1, 1 | `[B, 64, 32, 32]` |
| 2 | MaxPool2d | 64 | 3, 2, 1 | `[B, 64, 16, 16]` |
| 3 | Conv + BatchNorm + ReLU | 64 -> 128 | 3, 1, 1 | `[B, 128, 16, 16]` |
| 4 | MaxPool2d | 128 | 3, 2, 1 | `[B, 128, 8, 8]` |
| 5 | Conv + BatchNorm + ReLU | 128 -> 256 | 3, 1, 1 | `[B, 256, 8, 8]` |
| 6 | Conv + BatchNorm + ReLU | 256 -> 256 | 3, 1, 1 | `[B, 256, 8, 8]` |
| 7 | MaxPool2d | 256 | 3, 2, 1 | `[B, 256, 4, 4]` |
| 8 | Conv + BatchNorm + ReLU | 256 -> 512 | 3, 1, 1 | `[B, 512, 4, 4]` |
| 9 | Conv + BatchNorm + ReLU | 512 -> 512 | 3, 1, 1 | `[B, 512, 4, 4]` |
| 10 | MaxPool2d | 512 | 3, 2, 1 | `[B, 512, 2, 2]` |
| 11 | Conv + BatchNorm + ReLU | 512 -> 512 | 3, 1, 1 | `[B, 512, 2, 2]` |
| 12 | Conv + BatchNorm + ReLU | 512 -> 512 | 3, 1, 1 | `[B, 512, 2, 2]` |
| 13 | MaxPool2d | 512 | 3, 2, 1 | `[B, 512, 1, 1]` |
| Before 14 | Flatten from dimension 1 | 512 | — | `[B, 512]` |
| 14 | Linear | 512 -> 10 | — | `[B, 10]` |

The kernel entries above mean square `3x3` kernels. This gives eight convolution
blocks, five max-pooling layers, and one final linear layer. Keep the pooling
settings exactly as specified, including padding 1. Pass the final logits
directly to cross-entropy; the specified classifier has no extra hidden layer,
dropout, or output activation. Batch normalization makes the training/evaluation
mode switch essential for the required loss and accuracy curves.

### Part III: Manual PyTorch RNN (40 points)

1. Preserve the dataset's length convention: full palindrome length is `T`,
   `input_length = T - 1`, and `PalindromeDataset(input_length + 1)` includes
   the target. The supplied dataset generates fresh random samples on access;
   it is not a finite pre-generated training set.
2. Implement the recurrence explicitly in a time loop:
   `h_t = tanh(x_t W_xh + h_(t-1) W_hh + b_h)`, starting from zeros, then
   `logits = h_last W_hy + b_y`. Do not use `nn.RNN` or `nn.LSTM`. Return
   `[B, 10]` logits and compute cross-entropy only for the final target digit.
3. Choose a consistent input representation. The starter defaults to scalar
   digits (`input_dim=1`); reshape a batch from `[B, T-1]` to `[B, T-1, 1]`.
   One-hot input is an optional, separately documented variant with
   `input_dim=10`. Allocate the hidden state from the actual batch size and
   input device/dtype, and reset it between independent palindromes.
4. Use RMSprop and automatic differentiation. Each step should zero gradients,
   run the forward pass, backpropagate, clip gradients, and update parameters.
   Review the starter's legacy `clip_grad_norm` call when implementing it, and
   ensure the stopping condition performs exactly `train_steps` updates.
5. First train on `T=5` (`input_length=4`), targeting the brief's expected
   near-perfect accuracy. Then train fresh models over increasing lengths
   under a documented, comparable training budget. Evaluate on separate
   generated examples, record multiple seeds where practical, and plot
   accuracy against **full palindrome length** in a notebook. Discuss the
   10-class chance baseline (10%), vanishing/exploding gradients, and the need
   to remember the first digit until the final prediction.

### Report and reproducibility

Follow Assignment 1's separation between starter material and finished work.
When implementation begins, prepare a self-contained `submission/` directory
with `src/`, experiment notebooks, a report, dependency information, and run
instructions. Keep generated datasets in `data/`, plots and metrics in
`assets/`, and model weights in `checkpoints/`; these are ignored by Git.
The notebooks themselves should remain versioned.

The report must include model structures and layer parameters, input/output
shapes and intermediate matrix dimensions, training procedures, and analysis
supported by measurements and diagrams. Record seeds, splits, preprocessing,
hyperparameters, hardware, and selection criteria. Reuse the completed NumPy
code without modifying Assignment 1, and include the necessary NumPy modules
inside the final submission so it does not depend on a sibling assignment.

Package the finished work as `<studentnumber>_assignment2.zip`. Include all code
and notebooks needed to reproduce the results; embed report figures and provide
explicit regeneration commands for any omitted artifacts. The brief carries a
2025 deadline; consult the current course instructions for an applicable date.

## Labs 9 and 10: local references

The extracted notebooks are under `../labs/` with lowercase snake_case names.
Lab folders and all ZIP archives are ignored by Git.

| Lab / notebook | Coverage | Relevance |
| --- | --- | --- |
| 9: `conv_params.ipynb` | `Conv2d` padding, stride, kernel size, output channels, groups, padding modes, and spatial output-size calculations | Work out CNN layer dimensions; does not give the required reduced VGG architecture |
| 9: `rnn_tutorial.ipynb` | Finite palindrome dataset, scalar/one-hot inputs, RNN tensor shapes, recurrence, final-step prediction, and an `nn.RNN` API illustration | Closest conceptual reference for Part III; built-in recurrent modules are prohibited in the assignment |
| 9: `reference_code.ipynb` | Scratch RNN parameters, zero-state initialization, one-hot encoding, and outputs at every time step | Returns `[T * B, 10]` outputs; adapt the idea to final-step `[B, 10]` classification rather than copying it unchanged |
| 10: `manual_rnn.ipynb` | Manual `Linear`/tanh recurrence alongside `nn.RNN`, shifted sine-wave targets, MSE/Adam training, evaluation, and plots | Shows explicit time unrolling; the assignment instead needs final-digit classification with cross-entropy and RMSprop |

Lab 10 uses time-major `[sequence, batch, features]` inputs. Its final demo
chooses a CUDA device, but the models create initial hidden states on CPU;
device-aware state initialization is needed before using that demo on a GPU.
Its training call demonstrates the built-in model; the manually defined model
is a useful structural reference, not evidence of a completed assignment run.
