# Lab 4 – Explained (study notes, NOT for uploading)

What the code does, what my run gave, and how to explain it in the presentation. Numbers from my
run: Keras 3.15 on TensorFlow 2.22, **CPU only**, seed 42. Upload: `lab4.ipynb` + `report_lab4.pdf`.

---

## 1. The big picture in 30 seconds

- **Task 1:** a convolution is a sliding feature detector; pooling shrinks the maps. Max pooling
  keeps the strongest response, average pooling smooths, depthwise pooling pools across channels.
- **Task 2 (Fashion MNIST):** **CNN 89.8 % vs FCN 87.9 %**: weight sharing beats a dense layer on
  images, at 5× the parameters and ~20× the CPU time.
- **Task 3:** **ResNet-34** in Keras: 34 weight layers, **21,814,696 parameters** (= the published
  21.8 M). It learns CIFAR-10 to **62 % in 5 epochs** (lab 3 MLP: ~45 %).
- **Task 4:** **Xception** pre-trained on ImageNet, frozen, new head: **84.5 %** on 5 flower
  classes after 5 epochs; after unfreezing the top two blocks: **91.6 %**.

**Takeaway for the teacher:** *convolutions exploit the structure of images (local patterns, same
detector everywhere); skip connections make very deep CNNs trainable; and a CNN pre-trained on a
big dataset can be reused for a small one by training only a new head.*

---

## 2. Concepts you need

### Convolution
- A kernel (e.g. 3×3) slides over the image; each output pixel = weighted sum of the pixels under
  it. Output = **feature map**. Several kernels → several maps (channels).
- Filter tensor shape in TF: `(height, width, in_channels, out_channels)` → mine `(7, 7, 1, 6)`.
- **Padding "SAME"**: zeros around the border so the output has the same size (with stride 1).
  **"VALID"**: no padding, output shrinks. **Stride**: step of the slide; stride 2 halves the size.
- In a CNN the kernels are **learned**, not hand-made. Task 2's learned 7×7 filters look like
  noisy edge/blob detectors.
- **Weight sharing:** the same kernel at every position → few parameters, and a pattern learned
  once is detected anywhere (translation equivariance).

### Pooling
- **Max pooling 2×2 stride 2:** max of every 2×2 window; height/width halve (4× fewer values).
  Keeps "the feature is present somewhere here", gives some invariance to small shifts.
- **Average pooling:** the mean of the window; smooths, weakens thin features. Used mostly as
  **global average pooling** at the end of modern CNNs (one value per feature map).
- **Depthwise pooling:** pools across **channels** at each pixel (here max over groups of 3).
  Size unchanged, fewer channels. Keras has no layer for it → my `DepthPool` (reshape + max).
  It can give invariance to e.g. rotation if the filters detect the same pattern rotated.

### CNN architecture pattern (task 2)
- Conv → Conv → Pool, repeated; the number of filters doubles after each pool (64 → 128 → 256)
  as the maps get smaller, so the cost per layer stays similar. Then Flatten → Dense → Dropout →
  softmax.
- **Parameters of a conv layer** = k·k·in·out + out. E.g. 3·3·256·256 + 256 = 590,080.

### Residual units / ResNet (task 3)
- `output = relu(F(x) + x)`: the layers learn only the **residual** F(x). At init F ≈ 0, so each
  unit ≈ identity and the signal passes through 34 layers. In backprop the gradient also flows
  directly through the `+ x` → no vanishing gradient (compare lab 3 task 2, 100-layer sigmoid).
- When the unit uses stride 2 and doubles the filters, x and F(x) have different shapes → the skip
  path gets a **1×1 conv with stride 2** + BN. That happens 3 times (64→128, 128→256, 256→512).
- ResNet-34 = stem (7×7/2 conv + 3×3/2 max pool) + 3+4+6+3 = 16 units × 2 convs + dense:
  1 + 32 + 1 = **34**. (The 3 skip 1×1 convs are not counted.)
- `use_bias=False` in convs followed by BN: BN's shift (β) replaces the bias.

### Transfer learning (task 4)
- Low layers of a CNN learn general features (edges, textures), high layers task-specific ones.
  Reuse the ImageNet model's convolutional part (`include_top=False`), add a new head.
- **Freeze** the base first (`base.trainable = False`): a random head would otherwise send large
  gradients back and destroy the pre-trained weights. Train the head, then optionally **unfreeze
  the top blocks** and continue with a **small learning rate** (fine-tuning).
- `base(x, training=False)`: BN layers use their ImageNet statistics, even when unfrozen.
- **`preprocess_input`** must match what the model was trained with: Xception wants [-1, 1].
- Inputs must be resized to a fixed size (224×224 here; Xception's default is 299).

---

## 3. Results, task by task

### Task 1 – convolution and pooling
- Images: the two scikit-learn sample photos (temple, flower), 427×640, plus our own image
  `my_image.jpg` (winged-cat painting, 1200×943), centre-cropped to the 640:427 aspect ratio and
  resized to 427×640 so it is not stretched (`MY_IMAGE` in cell 1.1; `None` = only the two photos).
- Shapes: grey input (3, 427, 640, 1) → 6 maps (3, 427, 640, 6) → max/avg pool (3, 213, 320, 6)
  (427 // 2 = 213) → depthwise (3, 427, 640, 2).
- Sobel x map of the flower: **max pooling** max 2.96 → 2.96, mean 0.067 → 0.105; **average
  pooling** max 2.96 → 2.42, mean stays 0.067. → max keeps peaks, average keeps the mean.
- Depthwise max over (vertical line, horizontal line, Sobel x) looks like a grey photo: the line
  filters sum 7 pixels (values up to 7) and always beat Sobel (up to ~3). **Good point to make:**
  pooling across channels only makes sense if the channels are on the same scale.
- "Sharpen" looks grey/flat because imshow rescales its output (which has negative values) to the
  full grey range.

### Task 2 – CNN vs FCN (Fashion MNIST)

| | params | epochs (best) | s/epoch | test acc |
|---|---|---|---|---|
| FCN 300-100 | 266,610 | 10 (7) | 1.9 | **0.8787** |
| CNN (book) | 1,413,834 | 7 (4) | 39.6 | **0.8982** |

- Best val loss: CNN 0.278 vs FCN 0.335. FCN train acc 0.92 vs val ~0.87 → overfits.
- Per class (FCN → CNN): Coat 0.776 → 0.893, T-shirt 0.738 → 0.794, Pullover 0.785 → 0.813;
  **Shirt 0.758 → 0.707 (worse)**. Top CNN error: T-shirt → Shirt (155×).
- CNN train acc < val acc in the first epochs: mainly dropout 0.5 (only active in training); also, train acc is averaged over the epoch while the model improves, val acc is measured at the end (the FCN, no dropout, shows a small gap too: 0.835 vs 0.842 in epoch 1).
- Early stopping stopped the CNN at 7 epochs; the book gets ~92 % with more epochs. If asked
  "why not 92 %?": patience 3, val loss noisy; more epochs + lr schedule would help.

### Task 3 – ResNet-34
- `ResidualUnit` = custom Keras layer (main path list + skip path list, `call` adds them).
- Check: 33 conv + 1 dense = 34; **21,814,696 params** (224×224×3, 1000 classes).
- CIFAR-10, 5 epochs, Nadam, batch 64, 83 s/epoch (21.3 M params with 10 outputs):

| epoch | acc | val_loss | val_acc |
|---|---|---|---|
| 1 | 0.470 | 1.63 | 0.452 |
| 2 | 0.611 | 2.01 | 0.428 |
| 3 | 0.677 | 1.18 | 0.595 |
| 4 | 0.718 | 1.59 | 0.614 |
| 5 | 0.755 | 1.14 | 0.627 |

  Test **0.620**. Noisy validation: BN's moving averages lag behind the weights early on; the
  growing train/val gap = overfitting (21 M params, no augmentation). The ImageNet stem reduces
  32×32 to 8×8 immediately (last stage is 1×1): CIFAR ResNets use a 3×3 stride-1 stem.

### Task 4 – Xception transfer learning (flowers)
- Data: `flower_photos` = the same 3,670 images as `tf_flowers` (downloaded with
  `keras.utils.get_file`, so tensorflow_datasets was not needed). Classes: daisy, dandelion,
  roses, sunflowers, tulips. Split (seed 42): **2,753 / 550 / 367** (75/15/10 %).
- Pipeline: `tf.data` → decode JPEG → resize 224×224 → cache → shuffle (train) → batch 32.
  In the model: augmentation (flip, rotation 0.05, zoom 0.1; only active in training) →
  `preprocess_input` → Xception → GAP → Dropout 0.2 → Dense(5).
- **Frozen base:** 10,245 trainable of 20,871,725 (0.05 %). SGD lr 0.1, momentum 0.9, 5 epochs,
  ~60 s/epoch. Best val acc 0.866 (epoch 4). **Test 0.8447.** Noisy (train loss spike in epoch 2,
  val loss up in epoch 5): lr 0.1 is high.
- **Fine-tuning blocks 13–14:** 6,051,109 trainable, lr 0.01, 3 epochs, ~72 s/epoch. Val acc
  0.886, train 0.961. **Test 0.9155**, 31/367 wrong, macro F1 0.913. Roses weakest (recall 0.825,
  6 → tulips).
- Wrong examples in the figure: dandelion hidden by a butterfly → daisy; rose bush → tulips; a
  B&W photo of people labelled "tulips" (label noise).
- Full fine-tuning (all 21 M) would take ~8 min/epoch on CPU → that is why only the top blocks.

---

## 4. Assignment checklist

| Requirement | Where | ✔ |
|---|---|---|
| T1: convolution on a custom image, show results | nb 1.1–1.2, `t1_convolution.png` | ✔ |
| T1: max, depthwise and average pooling on those results | nb 1.3, `t1_pooling.png` | ✔ |
| T2: CNN for Fashion MNIST, compare with the FCN | nb 2.1–2.2, `t2_cnn_vs_fcn.png` | ✔ |
| T3: ResNet-34 in Keras | nb 3, summary + CIFAR check | ✔ |
| T4: load tf_flowers, split train/valid/test | nb 4.1 | ✔ |
| T4: pre-process and resize | nb 4.2 | ✔ |
| T4: Keras model with frozen pre-trained layers | nb 4.3 | ✔ |
| T4: train and report results | nb 4.4–4.5, `t4_xception.png`, classification report | ✔ |
| Report: plots + model summaries + per-epoch logs | `report_lab4.pdf` (4 pages) | ✔ |
| Written observations | "Observations, task 1–4" cells | ✔ |

---

## 5. Likely teacher questions

- **Why is a CNN better than an FCN on images?** Weight sharing + local connectivity: a pattern
  is learned once and found anywhere; far fewer weights per layer than connecting every pixel;
  pooling gives shift tolerance. The FCN loses the 2-D structure when it flattens.
- **Why does the CNN have more parameters then?** Most are in the deep 256-filter convs and the
  first dense layer (2304×128). Per layer, a conv is cheap in parameters but expensive in
  computation (applied at every position) → 20× slower on CPU.
- **Max vs average pooling?** Max: keeps the strongest activation, better for "feature present?".
  Average: keeps the mean, smooths; used as global average pooling before the classifier.
- **What is depthwise pooling for?** Invariance across channels (e.g. rotation, thickness, colour)
  instead of across space. Rarely used; Keras has no built-in layer.
- **Why skip connections?** Gradient flows through the additions; each unit only learns a
  correction to the identity; enables 34/50/152 layers.
- **Why the 1×1 conv on the skip path?** Shapes must match for the addition when the unit halves
  the size (stride 2) and doubles the channels.
- **Why freeze the base first?** The new head starts random → large errors → large gradients
  would wreck the pre-trained features. Train the head first, then unfreeze with a small lr.
- **Why `training=False` on the base?** BN layers keep their ImageNet statistics; updating them on
  small batches of flowers would shift the features.
- **Why resize to 224?** The network needs a fixed input size (the dense head after GAP doesn't,
  but batching does), and the pre-trained filters expect objects at a similar scale.
- **How to improve task 4?** Lower lr / schedule for the head, more fine-tuning epochs with early
  stopping, unfreeze more blocks, GPU.

---

## 6. Files

| File | What |
|---|---|
| `lab4.ipynb` | code + outputs + observations (upload) |
| `report_lab4.pdf` | 4-page report, one page per task (upload) |
| `make_report.py` | rebuilds the report from `results.json` + `figures/` |
| `results.json`, `figures/` | numbers and plots written by the notebook |
| `lab4_explained.md` | these notes (not for upload) |

Runtime of the full notebook on this laptop (CPU): about 30 min (CNN ~5 min, ResNet ~7 min,
Xception ~10 min). Datasets/weights are cached in `~/.keras/datasets` and `~/.keras/models`.
