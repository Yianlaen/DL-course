# Assignment 3 Report

> Yihao Jiang

## Part I. PyTorch LSTM

### 1.1 Manual LSTM for palindrome prediction

My LSTM starts both states at zero and loops over the $T-1$ visible digits. At each step, linear layers compute $W_x x_t + W_h h_{t-1}+b$ and split it into $a_g,a_i,a_f,a_o$.

$$
\begin{gathered}
g_t=\tanh(a_g),\quad i_t=\sigma(a_i),\quad f_t=\sigma(a_f),\quad o_t=\sigma(a_o),\\
c_t=f_t\odot c_{t-1} + i_t\odot g_t,\qquad h_t=o_t\odot\tanh(c_t).
\end{gathered}
$$

I used cross-entropy on the final ten logits $W_p h_{T-1}+b_p$, backpropagation through time, gradient clipping at norm 10, and RMSprop.

### 1.2 Accuracy versus palindrome length

The vanilla RNN from Assignment 2 has a 64-dimensional hidden state $h_t$. The LSTM has a 32-dimensional hidden state $h_t$ and a 32-dimensional cell state $c_t$.

| Model | Trainable weights (input + recurrent + output) | Trainable biases | Total trainable parameters |
| --- | ---: | ---: | ---: |
| Vanilla RNN | 640 + 4,096 + 640 = **5,376** | 74 | 5,450 |
| LSTM | 1,280 + 4,096 + 320 = **5,696** | 138 | 5,834 |

For each length and seed (42, 43, 44), both models used the same one-hot inputs, split, minibatch order, batch size (128), and RMSprop learning rate (0.001). Results are validation accuracy at epoch 100 (mean ± sample SD).

| Full length $T$ | Train / validation | Vanilla RNN (%) | LSTM (%) |
| ---: | ---: | ---: | ---: |
| 5 | 800 / 200 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| 10 | 4,000 / 1,000 | 80.03 ± 34.58 | 100.00 ± 0.00 |
| 20 | 4,000 / 1,000 | 85.10 ± 25.63 | 95.60 ± 7.45 |

Most of the gap came from seed 43. At $T=10$ and $T=20$, the RNN scored 40.1% and 55.5% on that seed, and the LSTM scored 100% and 87.0%.

### My assessment of the LSTM

Both models carried 64 state values. With 7.0% more trainable parameters, the LSTM achieved higher mean accuracy on longer palindromes. This suggests it used its state and parameters more efficiently on this task.

## Part II. Generative adversarial networks

### 2.1 GAN training on MNIST

I trained an unconditional GAN on 60,000 MNIST images scaled to $[-1,1]$. The generator maps noise $z\sim\mathcal{N}(0,I_{100})$ to a $28\times28$ grayscale image.

| Network | Dense layer widths | Activations | Trainable parameters |
| --- | --- | --- | ---: |
| MLP generator | 100 → 128 → 256 → 512 → 1,024 → 784 | LeakyReLU (slope 0.2) in hidden layers, batch normalization at widths 256, 512, and 1,024, then tanh at the output | 1,510,032 |
| MLP discriminator | 784 → 512 → 256 → 1 | LeakyReLU (slope 0.2) in hidden layers, one output logit | 533,505 |

I updated both networks once per batch with Adam (learning rate 0.0002, batch size 64, seed 42). The discriminator averaged binary cross-entropy (BCE) on real and generated images. The generator minimized $-\log D(G(z))$, where $D$ gives the probability that an image is real.

Over 75 epochs (70,350 updates per network), mean discriminator loss rose from 0.138 to 0.566 and generator loss fell from 5.747 to 1.174.

![Epoch-averaged discriminator and generator losses on MNIST](assets/p2t1_gan_losses.png)

### 2.2 Generated digits during training

The grids use the same 25 noise vectors (seed 43) and grayscale range at updates 0, 35,175, and 70,350.

![Three grids of 25 MNIST samples generated from the same noise vectors at initialization, halfway through training, and after the final update](assets/p2t2_mnist_samples.png)

The nearly gray initial samples became recognizable digits by halfway. The 5 in row 2, column 3 became clearer by epoch 75.

### 2.3 Latent interpolation from 0 to 3

Noise vectors 64 and 103 (zero-based, 512 draws, seed 45) generated a 0 and a 3. I interpolated between them with $G((1-\alpha)z_0+\alpha z_3)$ at $\alpha=k/8$ for $k=0,\ldots,8$.

![Nine MLP samples along a linear path from a 0 to a 3](assets/p2t3_latent_interpolation.png)

The lower loop is closed at $\alpha=3/8$ and opens on the left at $\alpha=1/2$.

### Additional experiments

#### 2.1 Convolutional generator and discriminator

| Network | Layer outputs (channels × height × width) | Operations | Trainable parameters |
| --- | --- | --- | ---: |
| Residual CNN generator | 100 → 192×7×7 → 128×14×14 → 64×28×28 → 1×28×28 | Dense projection, two residual upsampling blocks, then a 3×3 convolution and tanh | 1,463,553 |
| CNN discriminator | 1×28×28 → 64×14×14 → 128×7×7 → 192×3×3 → 1 | Three 4×4 convolutions (stride 2, padding 1), each with LeakyReLU(0.2). Flatten 1,728 values and map them to one logit. | 527,425 |

Each generator block uses 2× nearest-neighbor upsampling, two 3×3 convolutions with batch normalization, and a 1×1 skip projection. LeakyReLU(0.2) follows the first normalized convolution and the residual sum.

Both GANs used the same minibatch order, noise, and Adam settings through epoch 75 (seed 42). I resumed the CNN from its checkpoint for 25 more epochs.

| Generator / discriminator | Total trainable parameters | Epoch 75 BCE (D / G) | Epoch 100 BCE (D / G) |
| --- | ---: | ---: | ---: |
| MLP / MLP | 2,043,537 | 0.566 / 1.174 | — |
| Residual CNN / CNN | 1,990,978 | 0.467 / 1.527 | 0.402 / 1.874 |

![Mean discriminator and generator losses for the MLP and convolutional GANs](assets/p2_extra_gan_training.png)

From epoch 50 to 100, the CNN discriminator's loss fell from 0.527 to 0.402 and the generator's loss rose from 1.263 to 1.874. Each network reached 93,800 updates.

#### 2.2 Generated digits

Both models use the 25 fixed noise vectors and grayscale range from task 2.2.

![Fixed-noise samples from the MLP through epoch 75 and the CNN through epoch 100](assets/p2_extra_gan_samples.png)

At epoch 75, the CNN digit in row 4, column 2 could be a 2 or a 7. By epoch 100, the 5 in row 3, column 3 had a smoother top stroke, while the 0 in row 1, column 4 had become a 3. Legibility did not improve consistently across the grid.

#### 2.3 Latent interpolation

All three rows use the same 0 and 3 endpoints (noise indices 401 and 187, seed 45) and seven equally spaced intermediate vectors.

![Nine-image interpolations at MLP epoch 75 and CNN epochs 75 and 100 using identical noise endpoints](assets/p2_extra_gan_interpolation.png)

### My assessment of the GANs

With about two million trainable parameters each, the CNN produced less background noise and more clearly defined strokes and loops than the MLP at epoch 75. This illustrates the advantage of convolution for capturing the spatial structure of handwritten digits.

On the shared interpolation path, I could not identify some intermediate MLP images as digits. With the epoch-100 CNN, I could read a digit at every step as the strokes changed gradually from 0 through 5 to 3. This suggests the GAN learned the shapes of handwritten digits well enough to keep them recognizable throughout this transition.

Computing resources limited training to 100 epochs. I consider these results sufficient to illustrate adversarial training and interpolation between handwritten digits.
