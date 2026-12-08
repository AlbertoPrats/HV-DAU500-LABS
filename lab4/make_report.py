"""Builds report_lab4.pdf from results.json and figures/ (run after lab4.ipynb).

    python make_report.py
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.backends.backend_pdf import PdfPages

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "results.json")))
FIG = os.path.join(HERE, "figures")
W, H, M = 8.27, 11.69, 0.45          # A4 portrait, margin (inches)


class Report:
    """Stacks text blocks and images from top to bottom, starting a new page when full."""
    def __init__(self, path):
        self.pdf = PdfPages(path); self.fig = None; self.page = 0

    def new_page(self):
        if self.fig is not None:
            self._close_page()
        self.fig = plt.figure(figsize=(W, H)); self.y = H - M; self.page += 1

    def _close_page(self):
        self.fig.text(0.5, 0.012, f"DAU500 Lab 4 - page {self.page}", ha="center", fontsize=7, color="0.5")
        self.pdf.savefig(self.fig); plt.close(self.fig); self.fig = None

    def _need(self, h):
        if self.fig is None or self.y - h < M:
            self.new_page()

    def text(self, s, size=7.5, mono=False, bold=False, gap=0.06, color="black"):
        lines = s.strip("\n").split("\n")
        h = len(lines) * size * 1.3 / 72
        self._need(h)
        self.fig.text(M / W, self.y / H, "\n".join(lines), va="top", ha="left", fontsize=size,
                      family="monospace" if mono else "sans-serif",
                      weight="bold" if bold else "normal", color=color, linespacing=1.3)
        self.y -= h + gap

    def heading(self, s, size=11):
        self.text(s, size=size, bold=True, gap=0.05)

    def images(self, names, max_width=None, gap=0.08):
        # one or more figures side by side in one row, same height
        imgs = [mpimg.imread(os.path.join(FIG, n)) for n in names]
        aspects = [im.shape[1] / im.shape[0] for im in imgs]
        avail = min(W - 2 * M, max_width or 99) - 0.1 * (len(imgs) - 1)
        h = avail / sum(aspects)
        self._need(h)
        x = (W - (h * sum(aspects) + 0.1 * (len(imgs) - 1))) / 2
        for im, a in zip(imgs, aspects):
            ax = self.fig.add_axes([x / W, (self.y - h) / H, h * a / W, h / H])
            ax.imshow(im); ax.axis("off"); x += h * a + 0.1
        self.y -= h + gap

    def columns(self, blocks, size=6.2, gap=0.08, widths=None):
        # monospace text blocks side by side
        n = max(len(b.strip("\n").split("\n")) for b in blocks)
        h = n * size * 1.3 / 72
        self._need(h)
        widths = widths or [1 / len(blocks)] * len(blocks)
        x = M
        for b, f in zip(blocks, widths):
            self.fig.text(x / W, self.y / H, b.strip("\n"), va="top", ha="left",
                          fontsize=size, family="monospace", linespacing=1.3)
            x += f * (W - 2 * M)
        self.y -= h + gap

    def close(self):
        if self.fig is not None:
            self._close_page()
        self.pdf.close()


def compact_summary(text):
    """Keras' box-drawn model.summary() -> short plain table; runs of identical layers are merged."""
    rows, totals = [], []
    for line in text.split("\n"):
        if "│" in line:
            cells = [c.strip() for c in line.strip("│ ").split("│")]
            if len(cells) == 3 and cells[0] and not cells[0].startswith("Layer"):
                rows.append(cells)
        elif "Total params" in line:
            totals.append(line.strip())
    out, i = [f"{'Layer (type)':20s} {'Output shape':13s} {'Params':>8s}"], 0
    while i < len(rows):
        j = i
        typ = rows[i][0].split("(")[-1]
        while j + 1 < len(rows) and rows[j + 1][0].split("(")[-1] == typ and rows[j + 1][1:] == rows[i][1:]:
            j += 1
        name = typ.rstrip(")") if j == i else f"{j - i + 1} x {typ.rstrip(')')}"
        out.append(f"{name:20s} {rows[i][1]:13s} {rows[i][2]:>8s}")
        i = j + 1
    return "\n".join(out + totals)


def best_idx(h):
    return min(range(len(h["val_loss"])), key=lambda i: h["val_loss"][i])


def epoch_log(h, title, mark_best=True):
    b = best_idx(h) if mark_best else -1
    out = [title, f"{'ep':>3s} {'loss':>7s} {'acc':>7s} {'val_loss':>8s} {'val_acc':>7s}"]
    for i in range(len(h["loss"])):
        out.append(f"{i+1:3d} {h['loss'][i]:7.4f} {h['accuracy'][i]:7.4f} {h['val_loss'][i]:8.4f} {h['val_accuracy'][i]:7.4f}" + (" *" if i == b else ""))
    return "\n".join(out)


rep = Report(os.path.join(HERE, "report_lab4.pdf"))

# ================================================================== Task 1
s, st = R["t1_shapes"], R["t1_stats"]
rep.heading("DAU500 Lab 4 - Convolutional Neural Networks", 13)
rep.text("Alberto Prats | Keras 3.15 / TensorFlow 2.22 (CPU) | code: lab4.ipynb", 7.5, color="0.35")
rep.heading("Task 1 - Convolution and pooling on custom images")
rep.text(f"""Three colour images (scikit-learn photos temple and flower, 427x640, plus our own image, a winged-cat painting centre-cropped and resized to 427x640), converted to grey. Six hand-made kernels stacked into one (7,7,1,6) filter tensor,
tf.nn.conv2d with stride 1, SAME padding. Then 2x2 max pooling, 2x2 average pooling and depthwise max pooling (own layer, groups of 3 channels).""")
rep.images(["t1_convolution.png"])
rep.images(["t1_pooling.png"], max_width=6.6)
rep.columns([f"""Shapes (batch, height, width, channels)
input (grey)       {(s['input'][0], s['input'][1], s['input'][2], 1)}
feature maps       {tuple(s['feature_maps'])}
max pooling 2x2    {tuple(s['max'])}
avg pooling 2x2    {tuple(s['avg'])}
depthwise (3 -> 1) {tuple(s['depth'])}""",
f"""Sobel x map of the flower      max    mean
before pooling                {st['map_max']:5.2f}  {st['map_mean']:.3f}
max pooling                   {st['max_pool_max']:5.2f}  {st['max_pool_mean']:.3f}
average pooling               {st['avg_pool_max']:5.2f}  {st['avg_pool_mean']:.3f}"""], widths=[0.45, 0.55], size=6.5)
rep.text("""- Each kernel is a feature detector: Sobel keeps only edges (flat sky/background -> black), blur removes detail, line filters smear along their direction.
- Max/avg pooling halve height and width (4x fewer values), depthwise pooling keeps the size but reduces the channels (6 -> 2).
- Max pooling keeps the strongest response (peak unchanged, mean up): thin edges survive. Average pooling keeps the mean but lowers the peak:
  edges get blurred. Hence CNNs mostly use max pooling ("is the feature in this region?", small-shift invariance).
- Depthwise max needs channels on a comparable scale: the line maps (up to 7) dominate the Sobel maps (up to ~3), so the result looks like a photo.""")

# ================================================================== Task 2
rep.new_page()
F, C = R["fcn"], R["cnn"]
rep.heading("Task 2 - CNN vs fully connected network on Fashion MNIST")
rep.text("""55k train / 5k valid / 10k test, pixels in [0, 1]. Both: Nadam, batch 32, up to 15 epochs, early stopping on val_loss (patience 3,
best weights restored). FCN = the network of the earlier labs (300-100 ReLU). CNN = the book's Fashion MNIST CNN
(64-128-128-256-256 filters, 3 max-pool layers, dropout 0.5).""")
rep.images(["t2_cnn_vs_fcn.png"])
rep.images(["t2_learned_filters.png"])
tab = [f"{'':4s} {'params':>10s} {'epochs':>6s} {'best':>4s} {'s/epoch':>7s} {'test acc':>8s}"]
for name, r in [("FCN", F), ("CNN", C)]:
    tab.append(f"{name:4s} {r['params']:10,} {r['epochs']:6d} {r['best_epoch']:4d} {r['time_per_epoch']:7.1f} {r['test_acc']:8.4f}")
rep.columns([compact_summary(R["cnn_summary"]) + "\n\n" + compact_summary(R["fcn_summary"]),
             epoch_log(F["history"], "FCN training log (* = best epoch)") + "\n\n" + epoch_log(C["history"], "CNN training log")
             + "\n\n" + "\n".join(tab)], widths=[0.5, 0.5], size=6.0)
a, b, n = R["cnn_top_confusion"]
rep.text(f"""- CNN {C['test_acc']:.2%} vs FCN {F['test_acc']:.2%}; lower best val loss ({min(C['history']['val_loss']):.3f} vs {min(F['history']['val_loss']):.3f}). The FCN overfits (train acc 0.92, val ~0.87).
- Why: weight sharing - one small kernel is applied at every position, so a local pattern is learned once and found anywhere;
  pooling adds shift tolerance. The FCN flattens the image and must learn every pattern at every position.
- Biggest gains: Coat (+11.7 points), T-shirt (+5.6); Shirt stays hardest and gets worse (0.758 -> 0.707). Top CNN mistake: {a} -> {b} ({n}x).
- Cost: {C['params']/F['params']:.1f}x more parameters and {C['time_per_epoch']/F['time_per_epoch']:.0f}x slower per epoch on CPU. CNN train acc < val acc at first: dropout (train only) + train acc is an epoch average.""")

# ================================================================== Task 3
rep.new_page()
rc = R["resnet_cifar"]
rep.heading("Task 3 - ResNet-34 in Keras")
rep.text(f"""ResidualUnit layer: Conv3x3-BN-ReLU-Conv3x3-BN + skip connection (1x1 conv, stride 2, on the skip path when the shape changes), then ReLU.
Stem Conv7x7/2 + max pool, units 3x64, 4x128, 6x256, 3x512, global average pooling, softmax. 33 conv + 1 dense = 34 weight layers.
{R['resnet_params']:,} parameters for 224x224x3 input and 1000 classes (published ResNet-34: 21.8 M).""")
rep.columns([compact_summary(R["resnet_summary"]),
             epoch_log(rc["history"], "Short check on CIFAR-10 (32x32 input, 10 classes),\nNadam, batch 64, 5 epochs", False)
             + f"\n\ntest accuracy {rc['test_acc']:.4f}, {rc['time_per_epoch']:.0f} s/epoch\n({rc['params']:,} params)"],
            widths=[0.5, 0.5], size=6.0)
rep.images(["t3_resnet_cifar.png"], max_width=6.0)
rep.text(f"""- Skip connections: each unit learns only the residual F(x) in relu(F(x) + x), starts near the identity, and the gradient flows back through the
  additions, so 34 layers train without vanishing gradients (cf. lab 3 task 2). BN in every unit keeps the scale stable.
- After 5 epochs: {rc['test_acc']:.1%} test on CIFAR-10 vs ~45 % for the lab 3 MLP. Validation is noisy (BN running statistics lag behind the weights early
  in training) and the train/valid gap grows: 21 M parameters, no augmentation. The ImageNet stem shrinks 32x32 images to 8x8 too early.""")

# ================================================================== Task 4
rep.new_page()
fz, ft, sp = R["xception_frozen"], R["xception_finetune"], R["flowers_split"]
rep.heading("Task 4 - Transfer learning with a pre-trained Xception (tf_flowers)")
rep.text(f"""3,670 photos, 5 classes ({', '.join(R['flower_classes'])}), shuffled (seed 42) and split {sp['train']} train / {sp['valid']} valid / {sp['test']} test (75/15/10 %).
Pre-processing: decode JPEG, resize to 224x224, augmentation (flip, rotation, zoom; training only), xception.preprocess_input ([0,255] -> [-1,1]).
Model: Xception (ImageNet, include_top=False, frozen, training=False) -> global average pooling -> dropout 0.2 -> Dense(5, softmax).
Trainable: {R['xception_trainable']:,} of {R['xception_params']:,} parameters (0.05 %). SGD lr 0.1, momentum 0.9, 5 epochs. Then: blocks 13-14 unfrozen
({ft['trainable']:,} trainable), lr 0.01, 3 more epochs.""")
rep.images(["t4_samples.png"], max_width=6.5)
rep.images(["t4_xception.png"])
rep.images(["t4_predictions.png"])
rep.columns([epoch_log(fz["history"], "Frozen base (head only)", False) + f"\ntest accuracy {fz['test_acc']:.4f}  ({fz['time_per_epoch']:.0f} s/epoch)\n\n"
             + epoch_log(ft["history"], "Fine-tuning blocks 13-14", False) + f"\ntest accuracy {ft['test_acc']:.4f}  ({ft['time_per_epoch']:.0f} s/epoch)",
             "Test set after fine-tuning\n" + R["xception_report"].strip("\n") + f"\n\n{R['xception_n_wrong']} of {R['xception_n_test']} test images wrong"],
            widths=[0.47, 0.53], size=6.0)
rep.text(f"""- Frozen ImageNet features + a new linear head already give {fz['test_acc']:.1%} after 5 epochs: the pre-trained features transfer to flowers.
  The head training is noisy (lr 0.1 is on the high side). Unfreezing the top two blocks with a 10x smaller lr gives {ft['test_acc']:.1%} (+{(ft['test_acc']-fz['test_acc'])*100:.0f} points).
- Overfitting starts after fine-tuning (train 0.96 vs val 0.89). Weakest class: roses (confused with tulips). Several errors are hard/doubtful
  pictures (butterfly on a dandelion, whole rose bush, a B&W photo of people labelled tulips): label noise limits the accuracy.""")
rep.close()
print("written report_lab4.pdf,", rep.page, "pages")
