"""Builds report_lab3.pdf (one page per task) from results.json and figures/ (run after lab3.ipynb).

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
        self.fig.text(0.5, 0.012, f"DAU500 Lab 3 - page {self.page}", ha="center", fontsize=7, color="0.5")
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
        name = rows[i][0] if j == i else f"{j - i + 1} x ({typ}"
        out.append(f"{name:20s} {rows[i][1]:13s} {rows[i][2]:>8s}")
        i = j + 1
    return "\n".join(out + totals)


def best_idx(h):
    return min(range(len(h["val_loss"])), key=lambda i: h["val_loss"][i])


rep = Report(os.path.join(HERE, "report_lab3.pdf"))

# ================================================================== Task 1
m, c, lr = R["mnist"], R["mnist_const"], R["mnist_lr"]
o = R["mnist_other_lrs"]; k_small, k_big = list(o)
rep.heading("DAU500 Lab 3 - Learning rates, activations, optimizers", 13)
rep.text("Alberto Prats | Keras 3.15 / TensorFlow 2.22 (CPU) | code: lab3.ipynb | TensorBoard logs: logs/", 7.5, color="0.35")
rep.heading("Task 1 - Deep MLP on MNIST: learning-rate search + TensorBoard")
rep.text(f"""MLP 784-300-100-10 (ReLU, softmax), plain SGD, 55k train / 5k valid. LR search: 1 epoch, lr grown exponentially 1e-3 -> 10.
Loss lowest at lr {lr['lr_min_loss']:.2g}, shoots up at ~{lr['lr_shoot_up']:.2g}  ->  chosen lr = {lr['lr_best']:.2g}. Early stopping (patience 10), TensorBoard callback.""")
rep.images(["t1_lr_search.png", "t1_learning_curves.png"])
h = m["history"]; b = best_idx(h)
log = [f"Training log, run 2 (lr {m['lr']:.2g} + ReduceLROnPlateau)", f"{'ep':>3s} {'loss':>7s} {'acc':>7s} {'val_loss':>8s} {'val_acc':>7s} {'lr':>7s}"]
for i in range(len(h["loss"])):
    log.append(f"{i+1:3d} {h['loss'][i]:7.4f} {h['accuracy'][i]:7.4f} {h['val_loss'][i]:8.4f} {h['val_accuracy'][i]:7.4f} {h['learning_rate'][i]:7.4f}" + (" *" if i == b else ""))
log.append("* = best epoch (weights restored)")
res = f"""Results on the 10,000 test images
Run 1, constant lr {c['lr']:.2g}:  acc {c['test_acc']:.4f}  precision {c['precision']:.4f}
       ({len(c['history']['loss'])} epochs, best at {best_idx(c['history']) + 1}, then overfits)
Run 2, + halve lr on plateau:
       ACC {m['test_acc']:.4f}  PRECISION {m['precision']:.4f}  (> 0.98)
Other lrs, 15 epochs, constant:
  lr {k_small} (10x smaller): epoch-1 loss {o[k_small]['loss'][0]:.3f}
       (vs {c['history']['loss'][0]:.3f}), best val acc {max(o[k_small]['val_accuracy']):.4f}
  lr {k_big} (> shoot-up): loss = NaN, val acc {max(o[k_big]['val_accuracy']):.3f}

{compact_summary(R['mnist_summary'])}"""
rep.columns(["\n".join(log), res], widths=[0.5, 0.5])
rep.text(f"""- The LR curve shows 3 phases: too small (flat), good (steep drop), too large (explodes). The useful lr is just before the explosion.
- A constant large lr learns fast but overfits and bounces around the minimum ({c['test_acc']:.2%}). Lowering it on plateaus fine-tunes to {m['test_acc']:.2%}.
- 10x smaller lr = stable but slower; lr above the shoot-up point diverges (NaN, chance accuracy), as predicted by the 1-epoch sweep.""")

# ================================================================== Task 2
rep.new_page()
F, d = R["fashion"], R["fashion_diag"]
rep.heading("Task 2 - Fashion MNIST, 100 hidden layers: sigmoid vs ReLU vs ELU vs SELU")
rep.text(f"""100 x Dense(100) + softmax ({R['fashion_params']:,} params), standardized inputs, SGD lr 1e-3, 10 epochs. Init matched to the activation
(sigmoid: Glorot, ReLU/ELU: He, SELU: LeCun); bottom row of the first figure uses Glorot for all. Diagnosis on 1 batch before training.""")
rep.images(["t2_gradients_per_layer.png"], max_width=5.6)
rep.images(["t2_training.png"])
acts = list(F)
log = [f"{'':3s} " + " ".join(f"{a + ' (' + F[a]['init'].split('_')[0] + ')':^17s}" for a in acts),
       f"{'ep':>3s} " + " ".join(f"{'val_loss':>8s} {'val_acc':>8s}" for _ in acts)]
for i in range(10):
    log.append(f"{i+1:3d} " + " ".join(f"{F[a]['history']['val_loss'][i]:8.4f} {F[a]['history']['val_accuracy'][i]:8.4f}" for a in acts))
log.append("test" + "".join(f"{'':9s} {F[a]['test_acc']:8.4f}" for a in acts))
diag = [f"{'act | init':16s} {'std L1':>7s} {'std L100':>8s} {'|g| L1':>8s} {'|g| L100':>8s}"]
for k, v in d.items():
    a, i = k.split("|")
    diag.append(f"{a + ' | ' + i.split('_')[0]:16s} {v['std'][0]:7.3g} {v['std'][-1]:8.3g} {v['grad'][0]:8.3g} {v['grad'][-1]:8.3g}")
rep.columns(["\n".join(log), "Before training (L1 = next to input)\n" + "\n".join(diag)], widths=[0.6, 0.4], size=5.8)
rep.text(f"""- Sigmoid: vanishing gradients. |grad| drops ~10x every 1-2 layers towards the input and is exactly 0 in the first ~70 layers: no learning
  (loss stuck at ln 10 = 2.3026, {F['sigmoid']['test_acc']:.0%} = chance).
- ReLU + He keeps the scale at init but trains unstably ({F['relu']['test_acc']:.1%}); with Glorot the ReLU signal halves every layer (1e-16 at layer 100).
- ELU + He: activations grow 1 -> 6 (mild explosion) but trains well ({F['elu']['test_acc']:.1%}). SELU + LeCun self-normalizes (std ~1 in all 100 layers),
  gradients grow only slowly towards the input: best result ({F['selu']['test_acc']:.1%}). Activation and initialization must be chosen together.""")

# ================================================================== Task 3
rep.new_page()
p, bn, L, Op = R["cifar_plain"], R["cifar_bn"], R["cifar_lr"], R["optimizers"]
rep.heading("Task 3 - CIFAR-10: 20 x Dense(100), He + ELU, Nadam, early stopping, Batch Norm")
rep.text(f"""45k train / 5k valid / 10k test, pixels in [0, 1]. Early stopping on val_loss (patience 10). LR searched again for every model / optimizer.
BN version: BN after Flatten, then 20 x [Dense(no bias) -> BN -> ELU]. LR: no BN {p['lr']:.2g} (explodes at {L['noBN']['lr_shoot_up']:.2g}), BN {bn['lr']:.2g} (explodes at {L['BN']['lr_shoot_up']:.2g}).""")
rep.images(["t3_bn_comparison.png"])
tab = [f"{'':6s} {'lr':>8s} {'epochs':>6s} {'best':>4s} {'s/ep':>5s} {'total':>6s} {'val acc':>7s} {'test':>6s}"]
for name, r in [("no BN", p), ("BN", bn)]:
    tab.append(f"{name:6s} {r['lr']:8.2g} {r['epochs']:6d} {r['best_epoch']:4d} {r['time_per_epoch']:5.1f} {r['time']:5.0f}s {r['best_val_acc']:7.4f} {r['test_acc']:6.4f}")
log = [f"{'':3s} {'no BN':^31s} {'BN':^31s}", f"{'ep':>3s} " + 2 * f"{'loss':>7s} {'acc':>7s} {'v_loss':>7s} {'v_acc':>7s}"]
for i in range(0, max(p["epochs"], bn["epochs"]), 2):
    row = f"{i+1:3d} "
    for r in (p, bn):
        hh = r["history"]
        row += (f"{hh['loss'][i]:7.3f} {hh['accuracy'][i]:7.3f} {hh['val_loss'][i]:7.3f} {hh['val_accuracy'][i]:7.3f}" if i < r["epochs"] else " " * 31) + " "
    log.append(row)
rep.columns(["\n".join(tab) + "\n\n" + compact_summary(R["cifar_summary"]) + "\nwith BN: 518,498 params (10,144 non-trainable)",
             "Training log (every 2nd epoch)\n" + "\n".join(log)], widths=[0.42, 0.58], size=5.8)
rep.text(f"""- BN tolerates a {bn['lr']/p['lr']:.0f}x larger lr and converges faster in epochs (val acc after epoch 1: {bn['history']['val_accuracy'][0]:.3f} vs {p['history']['val_accuracy'][0]:.3f}, best epoch {bn['best_epoch']} vs {p['best_epoch']}),
  but each epoch is {bn['time_per_epoch']/p['time_per_epoch']:.1f}x slower and it overfits sooner: test {bn['test_acc']:.3f} vs {p['test_acc']:.3f}. He + ELU already keep this net stable,
  so BN gains speed in epochs, not accuracy.""")

rep.heading("Optimizers (no BN, 20 epochs each, own LR from the search)", 9.5)
rep.images(["t3_optimizers.png"])
tab = [f"{'optimizer':9s} {'lr':>8s} {'s/ep':>5s} {'loss ep1':>8s} {'loss ep20':>9s} {'v_acc ep5':>9s} {'best v_acc':>10s} {'best ep':>7s} {'test acc':>8s}"]
for name, r in Op.items():
    hh = r["history"]
    tab.append(f"{name:9s} {r['lr']:8.2g} {r['time_per_epoch']:5.1f} {hh['loss'][0]:8.3f} {hh['loss'][-1]:9.3f} {hh['val_accuracy'][4]:9.4f} {r['best_val_acc']:10.4f} {r['best_epoch']:7d} {r['test_acc']:8.4f}")
rep.text("\n".join(tab), 6.0, mono=True)
fl = lambda n: Op[n]["history"]["loss"][-1]
rep.text(f"""- Best lr differs per optimizer ({min(r['lr'] for r in Op.values()):.2g} - {max(r['lr'] for r in Op.values()):.2g}). Fastest training: Nesterov/Nadam/RMSProp (loss {fl('Nesterov'):.2f}); slowest: SGD ({fl('SGD'):.2f})
  and AdaGrad ({fl('AdaGrad'):.2f}, its step size only decays). Momentum/Adam in between. Cost per epoch is about the same for all.
- All reach the same ~45 % validation ceiling (set by the MLP architecture); the fast ones overfit earlier (Momentum best at epoch {Op['Momentum']['best_epoch']}, Nesterov {Op['Nesterov']['best_epoch']}).""")
rep.close()
print("written report_lab3.pdf,", rep.page, "pages")
