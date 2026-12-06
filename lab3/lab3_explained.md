# Lab 3 – Explained (study notes, NOT for uploading)

These notes explain what the code does, what the results were in my run, and how to interpret
them for the presentation. The numbers are from my own run (Keras 3.15 on TensorFlow 2.22, **CPU
only**, seed 42; two full runs gave identical numbers). Upload: `lab3.ipynb` + `report_lab3.pdf`.

---

## 1. The big picture in 30 seconds

- **Task 1 (MNIST):** find a good learning rate without trial and error: grow it exponentially
  for one epoch and see where the loss explodes. Then train to > 98 % and follow it in TensorBoard.
  → lr 0.23, **98.42 % accuracy / 98.41 % precision** (after adding a learning-rate schedule).
- **Task 2 (Fashion MNIST, 100 layers):** a very deep plain network only trains if the signal
  keeps its scale through all layers. Sigmoid: gradients vanish, **10 %** (chance). ReLU 69 %,
  ELU 81 %, **SELU 82 %** (self-normalizing).
- **Task 3 (CIFAR-10, 20×100 He+ELU):** Nadam + early stopping → 45 %. Batch Normalization:
  converges in fewer epochs and allows a 16× larger lr, but each epoch is 1.9× slower, and here it
  overfits sooner (43.8 %). Seven optimizers: adaptive/momentum methods train fastest, SGD and
  AdaGrad slowest, all hit the same ~45 % ceiling.

**One-sentence takeaway for the teacher:** *how well a deep network trains depends on keeping the
gradients at a healthy scale (activation + initialization + BN) and on the step size (learning
rate + optimizer). The LR search, the right activation/init pair and an adaptive optimizer fix
most of the problems, but they don't make an MLP a good image model.*

---

## 2. Concepts you need

### Learning-rate finder (used in tasks 1 and 3)
- Train **one epoch** and multiply the lr by a constant factor after every batch:
  `factor = (max_lr / min_lr) ** (1 / n_batches)`. For MNIST: 1e-3 → 10 over 1 719 batches
  (×1.00537 per batch).
- Plot loss vs lr (log x-axis). Three phases: **flat** (lr too small, almost no progress),
  **steep drop** (good lr), **explosion** (lr too large, the steps overshoot and diverge).
- **Keras 3 detail:** `logs["loss"]` in a batch callback is the *running mean* of the epoch, not
  the loss of that batch. My callback recovers the batch loss from the running sum:
  `batch_loss = mean·(b+1) − previous_sum`. The batch losses are noisy, so I also keep an
  exponential moving average (β = 0.98, with bias correction) and stop the sweep when it is 4×
  its minimum.
- **My rule:** lr at the minimum of the smoothed loss, but at most half of the shoot-up point
  (shoot-up = first point after the minimum where the loss is 1.5× the minimum). The book says
  "half of where the loss shoots up" → for MNIST 0.6/2 = 0.3; mine gives 0.23, practically the same.
- **Caveat (good to say):** the sweep is a quick heuristic. It conflates "learning during the
  epoch" with "lr effect", and the best lr for a long run is often a bit lower. That is why
  task 1 run 1 overfits/bounces and why the BN lr (4.5e-3) may be on the high side.

### TensorBoard
- `keras.callbacks.TensorBoard(log_dir=...)` writes loss/accuracy per epoch to
  `logs/<run>/train` and `logs/<run>/validation` (event files).
- Live: `tensorboard --logdir lab3/logs` (from the repo folder, with the venv python:
  `~/uni/DAU500/DAU500/bin/tensorboard --logdir lab3/logs`) → http://localhost:6006.
  In the notebook: uncomment the `%tensorboard --logdir logs/mnist` cell.
- The report's learning curves are read back **from the same event files** with
  `EventAccumulator`, so they are the TensorBoard curves. **Show TensorBoard live in the
  presentation**: select the four MNIST runs (`lr_0.233_constant`, `lr_0.233_plateau`,
  `lr_0.0233`, `lr_1.2`) and compare. The Fashion and CIFAR runs are logged too.

### Vanishing / exploding gradients
- Backprop multiplies, for every layer, (weight matrix) × (derivative of the activation). With
  100 layers the gradient at layer 1 is a product of ~100 such factors.
- Typical factor a bit < 1 → shrinks exponentially → **vanishing** (early layers don't learn).
  Typical factor a bit > 1 → grows exponentially → **exploding** (huge, unstable updates, NaN).
- **Initialization** sets the variance of the weights so that the signal keeps its scale:
  - Glorot (Xavier): Var = 2/(fan_in + fan_out). For sigmoid/tanh (and the Keras default).
  - He: Var = 2/fan_in. For ReLU-like: ReLU zeroes half the inputs, so 2× the variance.
  - LeCun: Var = 1/fan_in. Required for SELU.
- **Activations:**
  - sigmoid: saturates (derivative ≤ 0.25, ≈ 0 at the ends), outputs always positive.
  - ReLU: max(0, x). No saturation for x > 0, derivative exactly 1, but "dying ReLUs" (always
    negative → gradient 0 forever).
  - ELU: x for x > 0, α(eˣ − 1) for x < 0. Smooth, negative outputs → mean closer to 0, no dead units.
  - SELU: scaled ELU (λ ≈ 1.0507, α ≈ 1.6733) chosen so that with LeCun init + standardized
    inputs every layer's output converges to mean 0 / std 1 (**self-normalizing**). Only for
    plain Dense stacks, no normal dropout (AlphaDropout instead).

### Batch Normalization
- In every layer: normalize the batch to mean 0 / std 1, then scale and shift with learned
  γ, β. At test time it uses moving averages of mean/variance (the non-trainable parameters).
- Effects: much less sensitive to initialization and lr, allows larger lr, fights
  vanishing/exploding gradients, small regularizing effect. Cost: extra computation per layer
  and extra parameters. Dense layers before BN don't need a bias (`use_bias=False`), because
  BN's β does that job.
- Parameter check: no BN 500 210 params; with BN 518 498, of which 10 144 non-trainable
  (moving mean + variance: 2 × (3072 + 20·100) = 10 144 ✔).

### Optimizers (one line each)
| optimizer | idea | weakness |
|---|---|---|
| SGD | step = −lr · gradient | one step size for all directions: slow in flat directions |
| Momentum (β = 0.9) | velocity = 0.9·velocity − lr·gradient; step = velocity | can overshoot |
| Nesterov (NAG) | gradient measured at the look-ahead point (θ + 0.9·v) | |
| AdaGrad | divide by √(sum of all past squared gradients), per parameter | lr only decays → stops too early on deep nets |
| RMSProp | same, but exponential moving average of squared gradients (ρ = 0.9) | |
| Adam | momentum (avg of gradients) + RMSProp (avg of squared gradients) + bias correction | can generalize slightly worse |
| Nadam | Adam + Nesterov look-ahead | |

---

## 3. Task 1 – MNIST, step by step

**Setup.** 55 000 train / 5 000 validation / 10 000 test, pixels /255. MLP 784 → 300 ReLU →
100 ReLU → 10 softmax = **266 610 parameters** (784·300+300 = 235 500; 300·100+100 = 30 100;
100·10+10 = 1 010). Plain SGD so the lr is the only knob.

**LR search.** Lowest smoothed loss 0.380 at lr = 0.233; shoots up at ~0.6 → **lr = 0.233**.

**Run 1 – constant lr 0.233, early stopping (patience 10).**
- Epoch 1: val acc 0.971 already. Best val loss at **epoch 4**, then val loss rises while train
  loss goes to ~0.01 → overfitting. Early stopping ends at epoch 14, restores epoch 4.
- Test **97.76 %**, macro precision 97.75 % → just below the goal.
- Why: with a large constant step SGD keeps jumping around the minimum. It can't settle, and
  the model memorizes the training set quickly.

**Run 2 – same lr + `ReduceLROnPlateau(factor 0.5, patience 2)`** (performance scheduling).
- lr is halved whenever val loss doesn't improve for 2 epochs: 0.233 → 0.116 (ep 7) → 0.058
  (ep 9) → 0.029 → 0.015 → … Best epoch 9 (val acc 0.984), stops at 19.
- Test **98.42 % accuracy, 98.41 % macro precision** ✔ (> 98 %). Per-class precision
  0.975 (digit 3) to 0.996 (digit 1).
- Interpretation: big lr to get close fast, small lr to converge. This is the idea behind all lr
  schedules (exponential decay, 1cycle, …).

**Other lrs, 15 epochs each, constant.**
- lr 0.0233 (10× smaller): epoch-1 loss 0.440 vs 0.233 → slower start, but stable. It reached
  98.16 % val acc in 15 epochs; it overfits less because it moves more slowly.
- lr 1.2 (2× the shoot-up point): **loss = NaN** after the first steps, accuracy 9.8 % =
  chance. The sweep predicted that.

---

## 4. Task 2 – Fashion MNIST, 100 hidden layers

**Setup.** 100 × Dense(100) + Dense(10) = **1 079 410 parameters**. Inputs standardized (per
pixel mean 0 / std 1, needed for SELU, same for all to be fair). SGD lr 1e-3, 10 epochs, batch 32.
Each activation with its matched init (sigmoid–Glorot, ReLU/ELU–He, SELU–LeCun).

**Diagnosis before training** (one batch of 512; L1 = layer next to the input):

| activation, init | std L1 | std L100 | ‖grad‖ L1 | ‖grad‖ L100 | meaning |
|---|---|---|---|---|---|
| sigmoid, Glorot | 0.244 | 0.111 | **0** | 0.467 | gradient underflows to 0 below layer ~73: vanishing |
| ReLU, He | 0.83 | 0.73 | 2.3 | 3.2 | scale preserved ✔ |
| ELU, He | 1.04 | **6.09** | 65 | 54 | forward signal grows (He is tuned for ReLU, not ELU) |
| SELU, LeCun | 0.98 | 1.05 | 101 | 2.4 | std ≈ 1 everywhere ✔, gradient grows ~4 %/layer towards input |
| ReLU, Glorot | 0.78 | **3.6e-16** | 1e-15 | 5e-16 | signal halves every layer: total vanishing |
| ELU, Glorot | 1.00 | 0.012 | 0.09 | 0.016 | shrinks |
| SELU, Glorot | 1.23 | 0.98 | 56 | 1.8 | ≈ LeCun, because for 100×100 layers 2/(100+100) = 1/100 |

**Training (test accuracy after 10 epochs):**
- **sigmoid 10.0 %**: loss stays at 2.3026 = ln(10) (uniform guess over 10 classes) from epoch 2
  on. The first ~70 layers receive exactly zero gradient, so the network can't learn.
- **ReLU 68.8 %**: learns, but jumps around (val acc 0.72 → 0.65 → 0.76 → 0.68). Over 100 layers
  small changes are amplified, and some units die.
- **ELU 81.3 %**: fastest start (0.62 after epoch 1), smooth progress.
- **SELU 82.2 %**: best final result (val 0.836), steady improvement.
- Right plot (‖grad L1‖/‖grad L100‖ during training): stays within ~1–5 for ReLU/ELU/SELU (one
  spike for SELU at epoch 3). The gradient reaches the first layers, which is why they learn.

**What to say:** sigmoid → vanishing (saturation + positive outputs); wrong init → vanishing
even with ReLU; ELU+He → slight explosion but OK; SELU+LeCun → self-normalizing, best. The
activation function and the init must match. With BN or residual connections you'd avoid the
problem in other ways.

---

## 5. Task 3 – CIFAR-10

**Setup.** 45 000 train / 5 000 valid / 10 000 test, pixels /255. Flatten (3 072) → 20 ×
Dense(100, ELU, He) → Dense(10, softmax) = **500 210 params** (first layer 3072·100+100 =
307 300; 19 × 10 100; output 1 010).

### Nadam without vs with BN
| | lr (from search) | epochs | best epoch | s/epoch | total | best val acc | test acc |
|---|---|---|---|---|---|---|---|
| no BN | 2.8e-4 (explodes ~0.016) | 23 | 13 | 3.7 | 85 s | 0.454 | **0.450** |
| BN | 4.5e-3 (explodes ~0.41) | 17 | 7 | 7.0 | 120 s | 0.435 | **0.438** |

- **Is it converging faster?** In epochs, yes: val acc after epoch 1 is 0.353 vs 0.310, best
  epoch 7 vs 13, and the training loss falls much faster (train acc 0.65 at epoch 17 vs 0.58 at
  23). The LR curve with BN stays flat up to ~0.2, so BN tolerates much larger lr.
- **Training speed:** each epoch is 1.9× slower (batch statistics + scale/shift in all 21 BN
  layers). The total time is similar because it needs fewer epochs.
- **But not better here:** with the large lr and no regularization it overfits sooner (val loss
  rises from epoch 8), test 43.8 % vs 45.0 %. The book got an improvement with BN. The
  difference is plausible: He + ELU already keep a 20-layer net stable, so there is little left
  for BN to fix, and my lr rule picked a high lr. With a lower lr or dropout BN might win.
  (I didn't tune this further, so say it honestly as a possible explanation.)
- An MLP on flattened pixels ignores the 2-D structure → ~45–50 % is the normal ceiling. CNNs
  (lab 4) get 70–90 %.

### Optimizers (no BN, 20 epochs, no early stopping, own lr each)
| optimizer | lr | s/ep | loss ep 1 | loss ep 20 | best val acc (epoch) | test acc |
|---|---|---|---|---|---|---|
| SGD | 1.5e-3 | 2.6 | 2.008 | 1.321 | 0.451 (18) | 0.453 |
| Momentum | 5.0e-4 | 3.0 | 1.970 | 1.281 | 0.440 (8) | 0.447 |
| Nesterov | 5.0e-4 | 3.3 | 1.907 | **1.210** | 0.440 (10) | 0.422 |
| AdaGrad | 1.5e-3 | 3.0 | 1.964 | 1.370 | 0.452 (20) | 0.462 |
| RMSProp | 6.4e-5 | 3.4 | 1.970 | 1.214 | 0.448 (11) | 0.440 |
| Adam | 2.4e-4 | 3.3 | 1.974 | 1.252 | 0.442 (13) | 0.463 |
| Nadam | 2.8e-4 | 3.9 | 1.916 | 1.211 | 0.454 (13) | 0.446 |

- **The lr depends on the optimizer:** 6.4e-5 (RMSProp) to 1.5e-3 (SGD/AdaGrad), so each needs
  its own search. One shared lr would make the comparison meaningless.
- **Speed of training (train loss after 20 epochs):** Nesterov ≈ Nadam ≈ RMSProp (1.21) <
  Adam (1.25) < Momentum (1.28) < SGD (1.32) < AdaGrad (1.37). Momentum and per-parameter
  scaling both help. AdaGrad slows down because its accumulated squared gradients only grow.
- **Validation:** all end at ~44–46 %. The architecture limits accuracy, not the optimizer. The
  fast ones overfit earlier (Nesterov's val acc drops to 0.41 at the end). SGD/AdaGrad are still
  improving at epoch 20. The test accuracies differ by < 4 points, which is within run-to-run noise.
- **Cost per epoch** is almost the same (2.6–3.9 s). The optimizers differ in how many epochs
  they need, not in cost per epoch.
- Surprise worth mentioning: Momentum/Nesterov's chosen lr (5e-4) is *lower* than SGD's (1.5e-3).
  That is expected: with β = 0.9 the effective step is ~lr/(1−β) = 10× lr.

---

## 6. Assignment checklist

| Requirement | Where | ✔ |
|---|---|---|
| T1: deep MLP on MNIST, `keras.datasets.mnist.load_data()` | nb 1.1–1.2 | ✔ |
| T1: > 98 % precision | run 2: 98.41 % macro precision, 98.42 % acc | ✔ |
| T1: LR search by growing lr exponentially, plot error, find shoot-up point | nb 1.3, `t1_lr_search.png` | ✔ |
| T1: learning curves with TensorBoard | callback → `logs/mnist`, `t1_learning_curves.png` read from logs, show live | ✔ |
| T2: Fashion MNIST net with 100 hidden layers | nb 2.2 | ✔ |
| T2: sigmoid, ReLU, ELU, SELU | nb 2.3–2.4 | ✔ |
| T2: discuss vanishing/exploding gradients for each | per-layer gradient plots + discussion | ✔ |
| T3: CIFAR-10 via `keras.datasets.cifar10.load_data()`, softmax 10 | nb 3.1–3.2 | ✔ |
| T3: 20 hidden layers × 100, He init, ELU | `build_cifar_dnn` | ✔ |
| T3: Nadam + early stopping, LR search each time the model changes | nb 3.3–3.5 | ✔ |
| T3: add BN, compare curves, faster convergence?, training speed | nb 3.4, `t3_bn_comparison.png` | ✔ |
| T3: SGD → momentum, NAG, AdaGrad, RMSProp, Adam, Nadam, discuss | nb 3.5, `t3_optimizers.png` | ✔ (all 7 trained) |
| Report: plots + model summaries + per-epoch logs | `report_lab3.pdf` (3 pages) | ✔ |
| Upload code | `lab3.ipynb` | ✔ |

---

## 7. Likely teacher questions – short answers

- **Why grow the lr exponentially, not linearly?** Good lrs span orders of magnitude (1e-5…1).
  Exponential growth spends the same number of batches per decade.
- **Why not just take the lr at the minimum of the curve?** The minimum is where the loss is about
  to blow up. Slightly lower is safer. The book takes half of the shoot-up point. My pick
  (0.23) is between the two.
- **Why didn't run 1 reach 98 %?** Too large a constant lr: fast but it overfits and doesn't
  settle. Halving the lr on plateaus fixed it, with the same model and data.
- **Accuracy vs precision?** Precision per class = of the images predicted as class k, the
  fraction that really are k. Macro = average over the 10 classes. With balanced classes it's
  ≈ accuracy.
- **Why does sigmoid fail with 100 layers but works in small nets?** The derivative ≤ 0.25 is
  multiplied ~100 times → 0. In 2–3 layers that's still fine.
- **Why standardize inputs for SELU?** Self-normalization assumes inputs with mean 0 / std 1.
- **Why `use_bias=False` before BN?** BN subtracts the mean, so a bias would be cancelled.
  BN's β is the offset.
- **BN makes epochs slower, why use it?** Fewer epochs, larger lr, less sensitivity to init.
  In very deep nets (or CNNs) it is often what makes training possible at all.
- **Why is CIFAR-10 accuracy so low?** A fully connected net on raw pixels has no notion of
  locality or translation invariance. CNNs (next lab).
- **Why the differences between optimizers on the test set are small?** Same architecture
  ceiling. Early stopping picks the best epoch of each, and differences of 1–2 points are noise
  for a single seed.
- **Why CPU?** TensorFlow 2.22 in this venv can't load the CUDA libraries (torch has the GPU).
  These MLPs are small: ~1–7 s per epoch on 16 cores, the full notebook takes ~30 min.

---

## 8. Files

| File | What |
|---|---|
| `lab3.ipynb` | all code + outputs + discussion (upload) |
| `report_lab3.pdf` | 3-page report (upload) |
| `make_report.py` | rebuilds the PDF from `results.json` + `figures/` |
| `results.json` | all numbers (histories, LR searches, diagnostics) |
| `figures/` | the plots |
| `logs/` | TensorBoard event files (`mnist/`, `fashion100/`, `cifar/`) |

**Data note:** the official CIFAR-10 server was extremely slow, so the identical
`cifar-10-python.tar.gz` was downloaded from a mirror into Keras' cache. Keras checks its SHA-256
hash, so `load_data()` uses exactly the official file.
