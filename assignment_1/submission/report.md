# Assignment 1 Report

> Yihao Jiang

I used Codex to help generate scripts and draft this report. Since the coding issue is solve with it, I think doing more experiments will be better. The discussions under the 3 parts are hand-written.

## Part I: Perceptron

### Implementation and experimental setup

Sample 100 two-dimensional points per Gaussian class, labeled -1 and +1, with
seed 42. The baseline means are (0, 0) and (3, 3), with identity covariance.
Use 80 training and 20 test points per class (160/40 total), saved in
`data/perceptron_data.csv`.

To simplify the workflow, I also used the test set as a validation set when
choosing the epoch count and comparing learning-rate schedules. Reported test
accuracies therefore are not an independent final evaluation.

Use zero initialization and batch updates, averaging the gradient over
misclassified samples, including the bias.

### Results

After 50 epochs at $\eta=0.001$, training accuracy is 55.62% (89/160) and
test accuracy is 52.50% (21/40). The figure shows accuracy and mean perceptron
loss $L=\frac{1}{n}\sum_i\max(0,-y_i(w^Tx_i+b))$ after each epoch.

![Perceptron samples and learned decision boundary](assets/perceptron.png)

### Effect of Gaussian means and variances

Keep the first mean at (0, 0), set both covariances to $\sigma^2 I$, and vary
the second mean or $\sigma^2$. Other settings are unchanged.

| Dataset | Second mean | Variance | Training accuracy | Test accuracy |
| --- | --- | --- | --- | --- |
| Baseline | (3, 3) | 1 | 55.62% | 52.50% |
| Closer means | (0.5, 0.5) | 1 | 64.38% | 50.00% |
| Larger variance | (3, 3) | 4 | 83.12% | 72.50% |

Closer means and larger variance increase overlap. Constant-rate accuracy
oscillates. Baseline test accuracy ends at 52.50% despite higher accuracy
earlier. Results are final-epoch values for one seed. Plots show all 50 epochs
without smoothing.

![Closer means: decision boundary, accuracy, and loss](assets/perceptron_close_means.png)

![Larger variance: decision boundary, accuracy, and loss](assets/perceptron_high_variance.png)

### Oscillation, learning-rate scale invariance, and decay

Simply lowering the constant learning rate rescales this zero-initialized
perceptron's weights without changing predictions in exact arithmetic. This
**learning-rate scale invariance** means a smaller constant rate cannot fix
accuracy oscillation, although it scales down the raw loss.

**Inverse-time decay:** change the relative sizes of successive updates using

$$\eta_t = \frac{0.001}{t+1}, \qquad t=0,\ldots,49.$$

Later corrections receive smaller steps, reducing their influence on the boundary.

Use the same samples and 50 epochs for comparison:

| Dataset | Training accuracy with decay | Test accuracy with decay |
| --- | --- | --- |
| Baseline | 98.12% | 92.50% |
| Closer means | 56.88% | 55.00% |
| Larger variance | 86.88% | 82.50% |

Decay reduces loss spikes and steadies baseline/larger-variance accuracy, but
close means still oscillate. Final test accuracy improves in all three cases
at epoch 50.
Lower loss partly reflects smaller weights and does not alone imply better
classification.

![Baseline, inverse-time decay](assets/perceptron_decay.png)

![Closer means, inverse-time decay](assets/perceptron_close_means_decay.png)

![Larger variance, inverse-time decay](assets/perceptron_high_variance_decay.png)

### Linear-regression baseline

Fit scikit-learn's `LinearRegression` to the same training samples and labels
$y\in\{-1,+1\}$, minimizing mean squared error with an intercept. Classify
its continuous prediction as +1 at score $\geq0$ and -1 otherwise. The decision
boundary is $w^Tx+b=0$. This uses a linear model with a different loss and
a least-squares solution, without a learning-rate schedule.

| Dataset | Training accuracy | Test accuracy | Test MSE |
| --- | --- | --- | --- |
| Baseline | 98.75% | 100.00% | 0.186889 |
| Closer means | 65.00% | 65.00% | 0.917935 |
| Larger variance | 88.12% | 82.50% | 0.487684 |

![Linear-regression decision boundaries on the three Gaussian datasets](assets/perceptron_linear_regression.png)

### Discussion

I observe that, constant learning rate makes oscillating loss during training. Also, the term is not effecting gradient directions and the accuracies if we have zeroes as initial weights. So I choose to have a decaying learning rate, it shows a better result.

I also add a linear regression to show one of the best results one can get with a perceptron for this task. It shows that with a better optimizer, we can catch up with this baseline.

## Part II: Multi-layer Perceptron

### Task 1: Architecture and initialization

Implement affine layers, ReLU, softmax, and mean cross-entropy in NumPy.
Backpropagation was checked against numerical gradients. Use He initialization
$W=Z\sqrt{2/n_{\mathrm{in}}}$ with $Z_{ij}\sim\mathcal{N}(0,1)$ and zero biases.
This controls the initial activation scale rather than imposing a weight-norm
constraint. [He et al. (2015)](https://arxiv.org/html/1502.01852v1#S2.SS2)

For numerical stability, subtract the maximum logit before softmax exponentiation
and clip probabilities to $[10^{-12},1]$ in cross-entropy computations. These
avoid exponential overflow, $\log 0$, and division by zero.

### Tasks 2 and 3: Plain required run

Generate 1,000 `make_moons(noise=0.1)` points and randomly split them 80/20
(800 training, 200 test). Use seed 42 and one-hot labels. Train the default
$2\rightarrow20\rightarrow2$ network with full-batch gradient descent, learning
rate 0.01, and 1,500 epochs. Evaluate every 10 epochs, without regularization
or early stopping.

| Split | Accuracy | Cross-entropy |
| --- | --- | --- |
| Training | 88.00% (704/800) | 0.2243 |
| Test | 88.00% (176/200) | 0.2243 |

![Plain MLP samples, boundary, accuracy, and loss](assets/mlp_numpy.png)

### Plotting the decision boundary

Evaluate class-1 probabilities on a $150\times150$ grid and draw the
$p(y=1\mid x_1,x_2)=0.5$ contour with Matplotlib. The ReLU MLP gives a
piecewise-linear boundary. For standardized models, transform grid inputs with
the training-set scaler before prediction, while plotting the contour and data
in their original coordinates.

### Why the plain run stops at 88%

Training and test accuracy are both 88%,
and loss is still decreasing at epoch 1,500. To check whether optimization is
limiting progress, keep the same raw 800 training samples, seed-42 weights,
$2\rightarrow20\rightarrow2$ architecture, and full-batch GD. Change only
learning rate or update count, using training metrics for this diagnostic:

| Learning rate | Full-batch updates | Training accuracy | Training CE |
| --- | --- | --- | --- |
| 0.01 | 1,500 | 88% | 0.224251 |
| 0.01 | 10,000 | 98.125% | 0.070406 |
| 0.1 | 1,500 | 99.5% | 0.036657 |

![Plain MLP optimization diagnostic: training accuracy and loss](assets/mlp_plain_diagnostic.png)

The same network learns substantially better with more updates or a larger
step. The 88% result therefore indicates incomplete optimization under the
required settings, rather than an accuracy ceiling imposed by 20 hidden units.
The small train/test gap also does not suggest overfitting as the main issue.

### Training improvements

**Standardization:** subtract each feature's training mean and divide by its
training standard deviation. This puts features on comparable scales. Reuse
training statistics on held-out data to avoid information leakage.

**Adam:** maintain exponential moving averages of gradients and squared
gradients, then correct their initial bias from zero initialization. Update each
parameter using $\theta_t=\theta_{t-1}-\eta\hat m_t/(\sqrt{\hat v_t}+\epsilon)$,
where $\hat m_t$ smooths the update direction and $\hat v_t$ adapts its scale.

**L2 regularization:** add $\frac{\lambda}{2}\sum_l\|W_l\|_F^2$ to the objective,
giving an extra gradient $\lambda W_l$ that discourages large weights. Our Adam
implementation adds this gradient before updating its moments. Biases are excluded.

**Early stopping:** stop when validation loss fails to improve sufficiently for
a fixed number of evaluations (patience). Restore the minimum-validation-loss
checkpoint to retain the best observed model instead of the final iterate.

**Validation and grid search:** train each combination in a finite parameter
grid and compare validation metrics. Use the separate test split after choosing
the configuration and checkpoint, keeping test scores out of tuning decisions.

### Tuned run: Standardization, Adam, L2, and early stopping

Keep the same 200 test points and split the remaining data into 600 training
and 200 validation points. Standardize each feature as $z_j=(x_j-\mu_j)/s_j$,
fitting means and standard deviations on the 600 training points only. Apply
those same statistics to validation, test, and decision-boundary inputs.
Use full-batch Adam with learning rate 0.001,
$\beta_1=0.9$, $\beta_2=0.999$, and $\epsilon=10^{-8}$.
[Kingma and Ba (2015)](https://arxiv.org/abs/1412.6980)
Optimize mean cross-entropy plus $\frac{\lambda}{2}\sum_l\|W_l\|_F^2$, excluding
biases from L2.

Use $2\rightarrow20\rightarrow2$ (102 parameters) for the tuned run and all
ablations. Evaluate every 10 epochs. Stop after 20 evaluations without a
validation-loss improvement above $10^{-5}$, or at 3,000 epochs, and restore
the minimum-validation-loss checkpoint. Fix $\lambda=10^{-4}$. This run reaches
the 3,000-epoch limit before patience is exhausted. Evaluate the test set only
at the validation-selected checkpoint.

| Split | Accuracy | Cross-entropy |
| --- | --- | --- |
| Training | 100% (600/600) | 0.004029 |
| Validation | 100% (200/200) | 0.002527 |
| Test | 100% (200/200) | 0.002393 |

![Tuned 2→20→2 MLP samples, boundary, and training/validation curves](assets/mlp_tuned.png)

### Architecture grid: Learning speed

Compare 1/2 hidden layers and 20/40 units per layer (four configurations). Keep
the same split, standardized inputs, He initialization, full-batch Adam at
0.001, L2 $10^{-4}$, seed 42, and stopping rule. Set a shared validation CE
target of 0.01 before timing. Record its first crossing every 10 epochs, then
continue to stopping. CE excludes the L2 penalty.

Run sequentially with one BLAS thread to avoid CPU contention. Time includes
initialization, updates, validation, and checkpoint copies, excluding preprocessing,
plotting, and post-training evaluation. All four runs reach the 3,000-epoch cap.
These are single measurements on the same machine as Part III.

| Hidden layers | Units/layer | Target epoch | Time to target (s) | Best/stop epoch | Best val CE | Total time (s) | Epochs/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 20 | 1560 | 0.231 | 3000/3000 | 0.002527 | 0.446 | 6,719 |
| 1 | 40 | 1650 | 0.310 | 3000/3000 | 0.002770 | 0.561 | 5,350 |
| 2 | 20 | 1100 | 0.249 | 3000/3000 | 0.000667 | 0.678 | 4,426 |
| 2 | 40 | 430 | 0.160 | 3000/3000 | 0.000325 | 1.088 | 2,757 |

Best CE and accuracy are separate extrema over recorded checkpoints. No test
scores are used in this architecture comparison.

![Architecture grid: time to target, best validation CE and accuracy, and epoch throughput](assets/mlp_tuning.png)

### Standardization ablation

Fix $2\rightarrow20\rightarrow2$, L2 strength, initialization, Adam settings,
and the early-stopping rule. Reuse the standardized fit and train one raw-input
control.

| Inputs | Selected epoch | Validation accuracy | Validation cross-entropy |
| --- | --- | --- | --- |
| Raw | 3,000 | 100% | 0.004430 |
| Standardized | 3,000 | 100% | 0.002527 |

![Raw versus standardized inputs: accuracy and loss](assets/mlp_standardization.png)

### L2 ablation: Weight growth

Use standardized inputs, $2\rightarrow20\rightarrow2$, He initialization,
and Adam. Train both runs for 1,000 epochs without early stopping, changing only
$\lambda$ from 0 to 0.001. Track $\sqrt{\sum_l\|W_l\|_F^2}$, excluding biases. L2 changes the
training objective by adding a weight penalty, so compare weight norms and
accuracy instead of objective values.

| L2 strength | Initial weight norm | Final weight norm | Validation accuracy |
| --- | --- | --- | --- |
| 0 | 6.40 | 8.55 | 100% |
| $10^{-3}$ | 6.40 | 7.59 | 100% |

![L2 on/off: weight norms and validation accuracy](assets/mlp_l2_ablation.png)

### Initialization ablation

Keep the same standardized data, architecture, Adam settings, $\lambda=10^{-4}$,
and 1,000-epoch budget. Compare He initialization with unscaled
$W_{ij}\sim\mathcal{N}(0,1)$, using identical Gaussian draws and zero biases.
No early stopping or test evaluation is used in either quick ablation.

For independent zero-mean weights and symmetric preactivations, ReLU halves
the second moment, giving approximately
$\mathbb{E}[h_l^2]\approx\frac{n_{\mathrm{in}}\operatorname{Var}(W_l)}{2}\mathbb{E}[h_{l-1}^2]$.
He scaling keeps this multiplier near 1. In this shallow model, the only ReLU
layer has two inputs, so He and unscaled normal give identical hidden weights.
Only the output weights differ, with He scaling by $\sqrt{2/20}$. The benefit
of controlling activation growth across many hidden layers is not tested here.

| Initialization | Initial training cross-entropy | Final validation accuracy | Final validation cross-entropy |
| --- | --- | --- | --- |
| Unscaled normal | 0.4698 | 100% | 0.024660 |
| He | 0.3456 | 100% | 0.025439 |

![He versus unscaled normal initialization: validation accuracy and loss](assets/mlp_init_ablation.png)

### Discussion

The plain run shows a 0.88 accuracy, which is not good. So I let the model train more, also train with a larger learning rate, which showed better results.

Here, I think one hidden layer is enough for this easy pattern. And experiments show that this is right.

More layers show faster learning process. This is also intuitive because to let a very small model learn will encounter some resistance. But I think it is good to be cautious on this to prevent overfit.

Standardization shows some benefit. I think it is because one dimension has a higher variance, and can incur a higher loss during L2 regularization for the weights used to mitigate it. This can reduce accuracy in complex environments. But for the moons I think there is not much difference.

L2 regularization showed some effort in controlling the weights.

He initialization actually posed frictions during training. I think it is because there are only two layers of linear projection and the second layer is reducing the dimensionality, dividing by ${\frac{\text{fan-in}}{2}^{0.5}}$ makes it harder to learn. I believe He initialization will show its full potential in deeper networks.

I think some tricks like layer normalization and square ReLU introduced in class are potential but may not show its effect for this small toy dataset so I did not test them.

## Part III: Stochastic Gradient Descent

### Task 1: Batch GD, SGD, and mini-batches

Extend `train` with `method` and `batch_size`. Batch GD uses all training points
per update. SGD uses one, and mini-batch SGD uses the requested batch size.
Shuffle training indices each SGD epoch with a separate seed-42 RNG, include the
last partial batch, and average the gradient within each batch. An epoch is one
complete pass over the training set.

Each update uses $\theta\leftarrow\theta-\eta|B|^{-1}\sum_{i\in B}\nabla_\theta\ell_i$.
Small batches give more frequent, noisier gradient estimates. Shuffling changes
the sample order each epoch, avoiding repeated updates in a fixed sequence.

### Task 2: Required default run

Keep the Part II defaults: raw inputs, 800/200 train/test split,
$2\rightarrow20\rightarrow2$, He initialization, learning rate 0.01, and
1,500 epochs. Evaluate training and test metrics every 10 epochs. Use plain
SGD without Adam, L2, or early stopping.

| Method | Training accuracy | Test accuracy | Training CE | Test CE | Updates |
| --- | --- | --- | --- | --- | --- |
| Batch GD | 88% | 88% | 0.224251 | 0.224251 | 1,500 |
| SGD, batch size 1 | 100% | 100% | 0.000366 | 0.000088 | 1,200,000 |
| SGD, batch size 32 | 100% | 100% | 0.010109 | 0.007779 | 37,500 |
| SGD, batch size 128 | 98.38% | 99% | 0.067280 | 0.057711 | 10,500 |

The batch-size-1 SGD run takes 23.51 s (63.79 epochs/s). Its boundary follows
the moons, while the Part II default batch-GD boundary underfits. Batch-size-1
SGD makes 800 updates per epoch, so the runs have different update budgets
despite equal epoch counts. Batch sizes 32 and 128 make 25 and 7 updates per epoch, taking 1.00 s
and 0.47 s for training. Their lower loss than full-batch GD also reflects the
larger update budget. The lower loss alone does not isolate a benefit from
gradient noise.

![Default SGD samples, boundary, and training/test curves](assets/mlp_sgd_1.png)

![Batch size 32 at learning rate 0.01: samples, accuracy, and loss](assets/mlp_sgd_32.png)

![Batch size 128 at learning rate 0.01: samples, accuracy, and loss](assets/mlp_sgd_128.png)

### Task 2: Baseline comparison with scaled learning rates

To roughly match GD's cumulative step size per epoch, use
$\eta_B=\eta_{\mathrm{GD}}/K_B$, where $K_B=\lceil800/B\rceil$ is the number
of updates per epoch. This gives $1.25\times10^{-5}$ for batch 1, 0.0004 for
batch 32, and $0.01/7\approx0.00142857$ for batch 128. The latter includes a
final partial batch of 32 points.
Keep the same data, initialization, architecture, and 1,500 epochs. This is a
first-order match because gradients change after each update. Unequal batch
sizes also make the match approximate for an individual shuffled epoch.

| Method | Learning rate | Training accuracy | Test accuracy | Training CE | Test CE |
| --- | --- | --- | --- | --- | --- |
| Batch GD | 0.01 | 88% | 88% | 0.224251 | 0.224251 |
| SGD, batch size 1 | 0.0000125 | 88% | 88% | 0.224256 | 0.224259 |
| SGD, batch size 32 | 0.0004 | 88% | 88% | 0.224257 | 0.224259 |
| SGD, batch size 128 | 0.00142857 | 88% | 88% | 0.224249 | 0.224264 |

The results are nearly identical. The much lower loss of SGD at 0.01 above
therefore reflects its larger cumulative step size per epoch, rather than
establishing an advantage from stochastic updates alone. The batch-size-1 run
at learning rate $1.25\times10^{-5}$ takes 23.46 s (63.93 epochs/s) and still
makes 1,200,000 updates.
Batch sizes 32 and 128 take 1.03 s and 0.48 s, respectively.

![Batch-size-1 SGD with a scaled learning rate: samples, boundary, and training/test curves](assets/mlp_sgd_1_lr_1.25e-05.png)

![Batch size 32 at learning rate 0.0004: samples, accuracy, and loss](assets/mlp_sgd_32_lr_0.0004.png)

![Batch size 128 at learning rate 0.01/7: samples, accuracy, and loss](assets/mlp_sgd_128_lr_0.00142857.png)

### Task 2: Validation search and training cost

Use the same $2\rightarrow20\rightarrow2$ architecture as the Part II tuned
run, with He initialization, Adam, and L2 $\lambda=10^{-4}$. Reuse the
600/200/200 split and training-only standardization. Reset weights and Adam
states for each trial with seed 42. Search batch sizes
$\{1,4,16,32,64,128,256,600\}$ and Adam rates $\{10^{-4},10^{-3},10^{-2}\}$.
Batch size 600 is full-batch training for this split.

Set the validation target to mean cross-entropy $\leq 0.001$ before the search.
Evaluate every 10 epochs and record the first observed target-reaching epoch
and elapsed time. Continue training after reaching the target until 20
evaluations without an improvement above $10^{-5}$, or 3,000 epochs. Record
metrics at stopping before restoring the minimum-validation-loss checkpoint.
Choose the fastest target-reaching configuration. Test its best and stopped
checkpoints only after selection. Validation cross-entropy excludes the L2 penalty.

Run trials sequentially with one OpenBLAS thread on an Intel Core i7-13700KF.
Training time includes initialization, updates, monitoring, and checkpoint copies.
It excludes worker startup, preprocessing, plotting, and post-stop evaluation.
Each trial uses a fresh process. Measure its peak resident memory with Linux
`/proc/self/status` (`VmHWM`), including Python, libraries, data, and training
arrays. Record initial RSS and parameter/Adam-state sizes separately.

All 24 trials, target timings, stopped/best metrics, throughput, and memory
measurements are saved in `assets/mlp_batch_search.csv`. Curves are saved in
`assets/mlp_batch_histories.json`. Timings and memory are single measurements
per configuration on this machine.

16 of 24 configurations reach the target. NR marks trials that do not reach it
before stopping or the epoch limit. The fastest target-reaching rate for each
batch size is listed below.

| Batch size | Adam rate | Target epoch | Time to target (s) | Best/stop epoch | Total time (s) |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.01 | 20 | 0.440 | 30/230 | 5.26 |
| 4 | 0.01 | 30 | 0.170 | 110/310 | 1.83 |
| 16 | 0.01 | 120 | 0.187 | 200/400 | 0.63 |
| 32 | 0.01 | 140 | 0.130 | 310/510 | 0.47 |
| 64 | 0.01 | 220 | 0.120 | 620/820 | 0.44 |
| 128 | 0.01 | 330 | 0.114 | 690/750 | 0.26 |
| 256 | 0.01 | 480 | 0.123 | 810/960 | 0.25 |
| 600 | 0.01 | 1380 | 0.216 | 1840/1880 | 0.29 |

All runs at these selected rates stop after patience is exhausted. Stopped
metrics are measured before checkpoint restoration. Best validation CE is the
minimum observed in the run:

| Batch size | Stopped train CE | Stopped val CE | Stopped val accuracy | Best val CE | Epochs/s | Peak RSS (MiB) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.001308 | 0.000690 | 100% | 0.000685 | 43.7 | 200.3 |
| 4 | 0.001551 | 0.000894 | 100% | 0.000731 | 169.3 | 199.9 |
| 16 | 0.002196 | 0.001420 | 100% | 0.000778 | 633.3 | 200.1 |
| 32 | 0.001692 | 0.000914 | 100% | 0.000800 | 1,075.7 | 200.5 |
| 64 | 0.001625 | 0.000879 | 100% | 0.000800 | 1,869.9 | 200.7 |
| 128 | 0.001734 | 0.000914 | 100% | 0.000881 | 2,883.0 | 200.2 |
| 256 | 0.001833 | 0.000947 | 100% | 0.000871 | 3,880.5 | 200.6 |
| 600 | 0.001836 | 0.000973 | 100% | 0.000972 | 6,425.3 | 200.7 |

![Grid search: time to target, best validation CE, and best validation accuracy](assets/mlp_batch_search.png)

Best CE and best accuracy are the minimum CE and maximum accuracy across
recorded validation checkpoints. They may occur at different epochs.
Best accuracy reaches 100% in 22 of 24 settings, so CE provides a finer comparison.

Batch 128, rate 0.01, is fastest in this measured grid. It reaches the
target at epoch 330 after 0.114 s and 1,650 updates. Full-batch Adam
at rate 0.01 takes 0.216 s. Both learning rate and batch size affect time to target.

A first target crossing does not imply convergence. The selected run reaches
validation CE 0.000881 at its best checkpoint, then stops at 0.000914.
We therefore report the best checkpoint and the stopped model separately.

Peak process RSS ranges from 199.9 to 200.7 MiB across all trials, with
196.6–197.4 MiB resident before training. The 102 parameters occupy
0.0008 MiB and Adam moments 0.0016 MiB. Runtime libraries and full-split
monitoring dominate the footprint, masking batch-dependent activation storage.

![Time to target, total training time, epoch throughput, and peak RSS](assets/mlp_batch_cost.png)

The selected run stops at epoch 750 after 0.260 s and 3,750 updates.
Its best checkpoint is epoch 690:

| Checkpoint | Epoch | Train/val/test accuracy | Training CE | Validation CE | Test CE |
| --- | --- | --- | --- | --- | --- |
| Best validation | 690 | 100% / 100% / 100% | 0.001746 | 0.000881 | 0.000944 |
| At stopping | 750 | 100% / 100% / 100% | 0.001734 | 0.000914 | 0.001024 |

The complete search takes 111.22 s, including worker startup and result
recording. The fastest setting is specific to this grid, target, seed, and machine.

![Fastest target-reaching model: best-checkpoint boundary and training/validation curves](assets/mlp_batch_selected.png)

### Discussion

For task 1, I think SGD benefit from having more opportunities to tune the weights. If we reduce learning rate it shows almost the same results as BGD's. Actually I was expecting different results because of the noisy gradients but maybe the learning rate is too low to show this.

For task 2 I observe that even with the same learning rate BGD or MBGD is faster than SGD. One reason is with these learning rates, SGD starts to take a longer route, i.e. when learning rate is 0.01, SGD takes 20 epochs, 12000 updates to reach the loss target but MBGD with batch size 128 takes 330 epochs, 1650 updates to reach the target. Another reason is batch processing is just fast with modern architecture.

But BGD takes more memory if we want to process the data in parallel. If we process the points sequentially I would rather do it with SGD than accumulating gradients for BGD. We will have to deal with this with larger networks in real life.

## Reproducing the results

See [README.md](README.md) for dependencies and task-by-task commands.
