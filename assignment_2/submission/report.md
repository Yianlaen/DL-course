# Assignment 2 Report

> Yihao Jiang

## Part I: PyTorch MLP

### Task 1: Architecture

My Assignment 1 model is $2\rightarrow20\rightarrow2$, with ReLU in the hidden
layer and mean cross-entropy (CE) loss. NumPy computes softmax explicitly.
PyTorch passes logits to cross-entropy.

| Layer | Parameter shapes in PyTorch | Input -> output | Parameters |
| --- | --- | --- | --- |
| Linear + ReLU | $W:[20,2]$, $b:[20]$ | `[B, 2] -> [B, 20]` | 60 |
| Linear | $W:[2,20]$, $b:[2]$ | `[B, 20] -> [B, 2]` | 42 |
| Total | | | 102 |

### Task 2: NumPy/PyTorch comparison

I trained both models on the same 1,000 moons samples (`noise=0.1`), with an
800/200 training/test split and seed 42. Both used full-batch gradient descent
(GD) at 0.01 for 1,500 updates and ran in CPU float64.

Both models used He-normal weights, $W_{ij}\sim\mathcal{N}(0,2/n_{in})$,
and zero biases. PyTorch used `nn.init.kaiming_normal_` with `fan_in` mode
and ReLU gain.

| Implementation | Train accuracy | Test accuracy | Train CE | Test CE |
| --- | --- | --- | --- | --- |
| NumPy | 88.00% | 88.00% | 0.224251 | 0.224251 |
| PyTorch | 87.75% | 87.00% | 0.239785 | 0.245037 |

The initialization distributions match, but independent random draws give
different starting weights and training trajectories.

![Moons samples and NumPy/PyTorch decision boundaries](assets/mlp_boundary.png)

![NumPy and PyTorch accuracy trajectories](assets/mlp_accuracy.png)

![NumPy and PyTorch loss trajectories](assets/mlp_loss.png)

### Task 3: CIFAR-10 MLP

I split CIFAR-10's training images into 45,000 training and 5,000 validation
images, stratified with seed 42, and kept the official 10,000-image test set.

Pixels were divided by 255 and standardized using training-channel means
`(0.49114, 0.48211, 0.44645)` and population standard deviations
`(0.24687, 0.24343, 0.26160)`. Every image-model run used this split and preprocessing.

My image MLP has two hidden layers:

| Layer | Weight / bias shapes | Input -> output | Parameters |
| --- | --- | --- | --- |
| Flatten | — | `[B, 3, 32, 32] -> [B, 3072]` | 0 |
| Linear + ReLU | `[512, 3072]` / `[512]` | `[B, 3072] -> [B, 512]` | 1,573,376 |
| Linear + ReLU | `[256, 512]` / `[256]` | `[B, 512] -> [B, 256]` | 131,328 |
| Linear | `[10, 256]` / `[10]` | `[B, 256] -> [B, 10]` | 2,570 |
| Total | | | 1,707,274 |

All image runs used seed 42, 30 epochs, batches of 128, default PyTorch
initialization, and Adam at a fixed global learning rate of 0.001 with
$\beta=(0.9,0.999)$ and $\epsilon=10^{-8}$.
Each epoch processed 352 batches, including a final batch of 72 images.
[Adam documentation](https://docs.pytorch.org/docs/2.14/generated/torch.optim.Adam.html)

I evaluated the full training and validation splits after each epoch, with
augmentation and dropout disabled and batch normalization in evaluation mode.
I selected checkpoints by minimum validation CE, then evaluated them on the
test set after fixing the configurations. 
Image training used GPU FP16 autocast
with gradient scaling. GPU kernels were not forced deterministic.

| Run | Selected epoch | Train accuracy | Val accuracy | Test accuracy | Val CE | Test CE |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | 5 | 63.05% | 51.48% | 51.53% | 1.3982 | 1.4113 |

![CIFAR-10 MLP baseline curves](assets/cifar_mlp_baseline_curves.png)

At epoch 30, training accuracy was 93.46%, but validation accuracy
was 51.82% and CE was 3.3575, showing overfitting despite continued training progress.

The moons model and image MLP showed different problems: loss was still falling
on both moons splits, while the image MLP increasingly fit training data at the
expense of validation performance.

### Additional experiments: Dropout and weight decay

I tested each change from the same initial weights and batch order:

- **Dropout:** probability 0.3 after each hidden ReLU.
- **Weight decay:** Adam's coupled L2 penalty, $10^{-4}$, applied to all parameters.

The combined run enabled dropout and weight decay. Results are from the selected checkpoints:

| Run | Selected epoch | Train accuracy | Val accuracy | Test accuracy | Val CE | Test CE |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | 5 | 63.05% | 51.48% | 51.53% | 1.3982 | 1.4113 |
| + Dropout | 17 | 66.02% | 52.40% | 52.73% | 1.3569 | 1.3568 |
| + Weight decay | 6 | 64.78% | 53.38% | 52.47% | 1.3768 | 1.3742 |
| Both changes | 23 | 65.66% | 53.64% | 54.18% | 1.3347 | 1.3241 |

![MLP training and validation curves](assets/cifar_mlp_curves.png)

**Dropout:** selection moved from epoch 5 to 17 and validation CE fell to 1.3569,
consistent with slower overfitting.

**Weight decay:** test accuracy improved by 0.94 points, a modest benefit at this strength.

**Combined:** test accuracy reached 54.18%, a 2.65-point gain over baseline.
Validation CE fell to 1.3347, below either individual change.

#### Recognition examples

The MLP with dropout and weight decay recognized the cat and ship, but classified
the airplane as a ship.

![CIFAR-10 test predictions from the MLP with dropout and weight decay](assets/cifar_mlp_examples.png)

## Part II: PyTorch CNN

### Task 1: Reduced VGG architecture

My CNN follows lecture slides 90–92. Each convolution block is
`Conv2d(3x3, stride=1, padding=1) -> BatchNorm2d -> ReLU`. Every pool is
`MaxPool2d(3, stride=2, padding=1)`.

| Slide layer | Operation | Output shape | Conv / linear parameters | BN parameters |
| --- | --- | --- | --- | --- |
| Input | RGB image batch | `[B, 3, 32, 32]` | 0 | 0 |
| 1 | Conv 3 -> 64 + BN + ReLU | `[B, 64, 32, 32]` | 1,792 | 128 |
| 2 | Max pool | `[B, 64, 16, 16]` | 0 | 0 |
| 3 | Conv 64 -> 128 + BN + ReLU | `[B, 128, 16, 16]` | 73,856 | 256 |
| 4 | Max pool | `[B, 128, 8, 8]` | 0 | 0 |
| 5 | Conv 128 -> 256 + BN + ReLU | `[B, 256, 8, 8]` | 295,168 | 512 |
| 6 | Conv 256 -> 256 + BN + ReLU | `[B, 256, 8, 8]` | 590,080 | 512 |
| 7 | Max pool | `[B, 256, 4, 4]` | 0 | 0 |
| 8 | Conv 256 -> 512 + BN + ReLU | `[B, 512, 4, 4]` | 1,180,160 | 1,024 |
| 9 | Conv 512 -> 512 + BN + ReLU | `[B, 512, 4, 4]` | 2,359,808 | 1,024 |
| 10 | Max pool | `[B, 512, 2, 2]` | 0 | 0 |
| 11 | Conv 512 -> 512 + BN + ReLU | `[B, 512, 2, 2]` | 2,359,808 | 1,024 |
| 12 | Conv 512 -> 512 + BN + ReLU | `[B, 512, 2, 2]` | 2,359,808 | 1,024 |
| 13 | Max pool | `[B, 512, 1, 1]` | 0 | 0 |
| Before 14 | Flatten | `[B, 512]` | 0 | 0 |
| 14 | Linear 512 -> 10 | `[B, 10]` | 5,130 | 0 |
| Total | | | **9,231,114 including BN** | |

Convolution weights have shape `[out, in, 3, 3]` and biases `[out]`, giving
$C_{out}(9C_{in}+1)$ parameters. Batch normalization adds a scale and bias per
channel. Its running statistics are buffers. 
The spatial-size formula
$\lfloor(H+2p-k)/s\rfloor+1$ gives $32\rightarrow16\rightarrow8\rightarrow4
\rightarrow2\rightarrow1$ through the pools, leaving 512 classifier inputs.

All runs retained default convolutional and linear initialization. The classifier
returned logits for cross-entropy. Validation used stored batch-normalization
statistics. [BatchNorm documentation](https://docs.pytorch.org/docs/2.14/generated/torch.nn.BatchNorm2d.html)

### Task 2: Baseline performance

The baseline used the image-training settings from Part I, without augmentation
or weight decay. Checkpoint selection used minimum validation CE.

| Run | Selected epoch | Train accuracy | Val accuracy | Test accuracy | Val CE | Test CE |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | 7 | 92.08% | 82.46% | 81.49% | 0.5386 | 0.5807 |

![CIFAR-10 CNN baseline curves](assets/cifar_cnn_baseline_curves.png)

Validation CE was lowest at epoch 7, while accuracy peaked later
at 85.36%. Accuracy and CE can prefer different checkpoints because CE penalizes
confident mistakes.

### Additional experiments: Augmentation and weight decay

I separately added crop/flip augmentation and weight decay
$10^{-4}$, then combined them. Architecture, initial weights,
batch order, and training budget stayed fixed.

I padded each 32×32 training image with four zero-valued pixels on each side,
then randomly cropped a 32×32 window to shift the object's position. 
I also mirrored each image horizontally with a 50% probability before standardization.
Validation and test images were unchanged.

Weight decay included biases and batch-normalization parameters.

| Run | Selected epoch | Train accuracy | Val accuracy | Test accuracy | Val CE | Test CE |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | 7 | 92.08% | 82.46% | 81.49% | 0.5386 | 0.5807 |
| + Crop and flip | 21 | 94.23% | 87.24% | 87.22% | 0.3899 | 0.4061 |
| + Weight decay | 7 | 89.41% | 81.78% | 80.03% | 0.5581 | 0.6038 |
| Both changes | 24 | 93.17% | 87.86% | 86.25% | 0.3946 | 0.4351 |

![CNN training and validation curves](assets/cifar_cnn_curves.png)

**Crop and flip:** the strongest individual change improved test accuracy by
5.73 points, supporting the benefit of spatial variations during image training.

**Weight decay:** test accuracy fell by 1.46 points, so the penalty that helped
the MLP did not help this CNN on its own.

**Combined:** test accuracy reached 86.25%, compared with
81.49% for baseline and 87.22% for augmentation alone. Adding weight decay
did not improve the augmented model's test accuracy.

At epoch 30, training/validation accuracy was 98.00%/83.22% for baseline
and 93.50%/86.46% for the combined run. Its minimum validation CE and peak
validation accuracy (87.86%) both occurred at epoch 24.

#### MLP comparison and remaining errors

The combined CNN exceeded the combined MLP by 32.07 test-accuracy points
(86.25% versus 54.18%). Local filters and weight sharing suit images, but the
CNN also had more parameters: 9.23 million versus 1.71 million.

![CIFAR-10 test confusion matrices](assets/cifar_confusion.png)

Cats and dogs had CNN recalls of 70.4% and 83.2%.
86 of 1,000 dogs were classified as cats, compared with 246 for the MLP.

## Part III: Manual PyTorch RNN

### Task 1: Model and training

For a palindrome of full length $T$, my RNN receives the first $T-1$ digits
and predicts the last digit, which equals the first input digit. Each input
digit is a ten-dimensional one-hot vector.

$$h_t=\tanh(x_tW_{xh}^T+h_{t-1}W_{hh}^T+b_h),\qquad
o=h_{T-1}W_{hy}^T+b_y,\qquad h_0=0.$$

| Quantity | Shape / computation | Parameters |
| --- | --- | --- |
| Inputs | `[B, T-1, 10]` | 0 |
| Input projection | `[B, 10] @ [10, 128] + [128] -> [B, 128]` | 1,408 |
| Recurrent projection | `[B, 128] @ [128, 128] -> [B, 128]` | 16,384 |
| Hidden activation | `tanh(input + recurrent)` | 0 |
| Output projection | `[B, 128] @ [128, 10] + [10] -> [B, 10]` | 1,290 |
| Total | | 19,082 |

I used default `nn.Linear` initialization, precomputed input projections, and
looped through hidden states with a fresh zero state for each batch. 
Training used autograd, CPU float32, RMSprop at 0.001 (default $\alpha=0.99$ and
$\epsilon=10^{-8}$), hidden width 128, batches of 128, and 10,000 updates.
Cross-entropy used only the final output. Gradients were clipped to norm 10.
Neither `nn.RNN` nor `nn.LSTM` was used.

Training batches were freshly generated by uniform digit sampling and mirroring.
I evaluated 2,000 fixed validation draws every 500 updates, selected minimum
validation CE, then evaluated 10,000 separately seeded test draws. Sequences
could repeat across splits, especially at short lengths.

### Task 2: Accuracy versus palindrome length

I trained separate models at $T\in\{5,10,15,20,25,30\}$ with seeds 42, 43,
and 44. Equal update counts gave longer sequences more computation per run.

All results are means ± sample standard deviation (SD) over these three seeds.
Plots show ±1 SD as error bars or shaded bands. CE is rounded to four decimals. Zero entries include rounding and float32 precision effects.

| Full length T | Test accuracy (%) | Test CE |
| --- | --- | --- |
| 5 | 100.00 ± 0.00 | 0.0000 ± 0.0000 |
| 10 | 100.00 ± 0.00 | 0.0000 ± 0.0000 |
| 15 | 43.30 ± 15.13 | 0.9572 ± 0.3057 |
| 20 | 61.49 ± 39.84 | 0.7237 ± 0.8214 |
| 25 | 63.57 ± 40.49 | 0.7536 ± 0.8411 |
| 30 | 28.92 ± 14.81 | 1.5270 ± 0.1770 |

![One-hot RNN accuracy and loss versus length](assets/rnn_baseline_length.png)

The one-hot baseline reached 100% test accuracy for every seed at $T=5$ and
$T=10$. Mean accuracy was 43.30% at $T=15$ and 28.92% at $T=30$.

Longer recurrences can weaken the influence of early inputs. Variation across
seeds also shows that training success affects the measured memory horizon.

### Additional experiments: Orthogonal recurrent initialization

I initialized $W_{hh}$ orthogonally with gain 1. Both variants used one-hot
inputs, the same initial input/output weights and biases, identical data draws,
and the same training budget. Only recurrent initialization changed.
Orthogonality was not constrained during training.

| Full length T | Default accuracy (%) | Orthogonal accuracy (%) | Default CE | Orthogonal CE |
| --- | --- | --- | --- | --- |
| 5 | 100.00 ± 0.00 | 100.00 ± 0.00 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| 10 | 100.00 ± 0.00 | 100.00 ± 0.00 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| 15 | 43.30 ± 15.13 | 100.00 ± 0.00 | 0.9572 ± 0.3057 | 0.0000 ± 0.0000 |
| 20 | 61.49 ± 39.84 | 76.71 ± 40.33 | 0.7237 ± 0.8214 | 0.4067 ± 0.7045 |
| 25 | 63.57 ± 40.49 | 19.80 ± 0.26 | 0.7536 ± 0.8411 | 1.6643 ± 0.0688 |
| 30 | 28.92 ± 14.81 | 95.77 ± 6.82 | 1.5270 ± 0.1770 | 0.0845 ± 0.1129 |

![Default and orthogonal recurrent initialization across lengths](assets/rnn_length.png)

Orthogonal initialization raised mean accuracy at $T=15$ from 43.30% to
100.00%, but achieved only 19.80% at $T=25$, followed by 95.77% at
$T=30$. 
The benefit was not uniform across lengths. The recurrent matrix starts
norm-preserving, but tanh and subsequent updates can still change gradient flow.

### Additional experiments: GLU recurrence

I replaced tanh with a gated linear unit:

$$[a_t,g_t]=W_xx_t+W_hh_{t-1}+b,\qquad
h_t=a_t\odot\sigma(g_t).$$

The input and recurrent projections each produce 256 features, split into two
128-dimensional branches. The GLU keeps a 128-dimensional hidden state and the
same classifier, with 36,874 parameters versus the tanh model's 19,082.

It has no explicit forget gate or direct additive carry of the previous state.
[GLU definition](https://docs.pytorch.org/docs/2.14/generated/torch.nn.GLU.html)

I used the same one-hot data, seeds, RMSprop settings, clipping, and 10,000-update
budget. Results are three-seed means ± sample SD at minimum-validation-CE
checkpoints.

| Full length T | GLU accuracy (%) | GLU CE |
| --- | --- | --- |
| 5 | 100.00 ± 0.00 | 0.0000 ± 0.0000 |
| 10 | 100.00 ± 0.00 | 0.0000 ± 0.0000 |
| 15 | 100.00 ± 0.00 | 0.0000 ± 0.0000 |
| 20 | 100.00 ± 0.00 | 0.0000 ± 0.0000 |
| 25 | 70.12 ± 51.69 | 0.8180 ± 1.2883 |
| 30 | 9.86 ± 0.25 | 2.3037 ± 0.0006 |

![Tanh, orthogonal initialization, and GLU across palindrome lengths](assets/rnn_glu_length.png)

GLU reached 100.00% at $T=15$, but fell to 9.86% at
$T=30$, compared with 28.92% for default tanh and 95.77% for orthogonal tanh.

The gate did not preserve long-range information reliably. Its linear branch
is unbounded, so GLU also does not constrain the hidden-state norm.

The larger parameter count makes this an architecture comparison rather than
a parameter-matched test of gating alone.

### Additional analysis: Training stability and gradient sensitivity

#### Training stability at T = 20

Final validation accuracy precedes checkpoint restoration.

| Model | Selected val accuracy (%) | Test accuracy (%) | Test CE | Final val accuracy (%) |
| --- | --- | --- | --- | --- |
| Default tanh | 61.35 ± 39.66 | 61.49 ± 39.84 | 0.7237 ± 0.8214 | 50.85 ± 45.48 |
| Orthogonal tanh | 76.43 ± 40.82 | 76.71 ± 40.33 | 0.4067 ± 0.7045 | 76.63 ± 40.47 |
| GLU | 100.00 ± 0.00 | 100.00 ± 0.00 | 0.0000 ± 0.0000 | 100.00 ± 0.00 |

![RNN validation trajectories: three-seed mean with SD bands](assets/rnn_ablations.png)

The shaded bands show that learning trajectories vary across seeds, including
runs that learn a solution and later lose accuracy.

#### Gradient sensitivity

I plotted the norm of the final cross-entropy gradient with respect to each
input vector at $T=30$. Each seed's curve was divided by its maximum, then
averaged over three seeds with ±1 SD shading.

![Input-gradient sensitivity at T=30: three-seed mean with SD bands](assets/rnn_sensitivity.png)
