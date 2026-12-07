"""Builds report_lab5.pdf from results.json and figures/ (run after lab5.ipynb).

    python make_report.py
"""
import json, os, re, textwrap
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
        self.fig.text(0.5, 0.012, f"DAU500 Lab 5 - page {self.page}", ha="center", fontsize=7, color="0.5")
        self.pdf.savefig(self.fig); plt.close(self.fig); self.fig = None

    def _need(self, h):
        if self.fig is None or self.y - h < M:
            self.new_page()

    def text(self, s, size=7.5, mono=False, bold=False, gap=0.06, color="black"):
        if not mono:
            s = re.sub(r"\n  (?=\S)", " ", s)      # join manual continuation lines, then re-wrap
        lines = s.strip("\n").split("\n")
        if not mono:                     # wrap long lines so they stay inside the margins
            width = int(140 * 7.5 / size)
            lines = [w for l in lines for w in (textwrap.wrap(l, width, subsequent_indent="  " if l.lstrip().startswith(("-", "  ")) else "")
                                                 or [""])]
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


SD = R["data"]["sd"]


def ts_log(key, title):
    """Per-epoch log of a forecasting model: loss (MSE, standardised) and MAE in deg C for train / valid / test."""
    h = R["ts"][key]["history"]; b = best_idx(h)
    out = [title, f"{'ep':>3s} {'loss':>7s} {'val_loss':>8s} {'MAE tr':>7s} {'MAE va':>7s} {'MAE te':>7s}"]
    for i in range(len(h["loss"])):
        out.append(f"{i+1:3d} {h['loss'][i]:7.4f} {h['val_loss'][i]:8.4f} {h['mae'][i]*SD:7.3f} {h['val_mae'][i]*SD:7.3f} {h['test_mae'][i]*SD:7.3f}"
                   + (" *" if i == b else ""))
    return "\n".join(out)


def cls_log(h, title):
    b = best_idx(h)
    out = [title, f"{'ep':>3s} {'loss':>7s} {'acc':>7s} {'val_loss':>8s} {'val_acc':>7s}"]
    for i in range(len(h["loss"])):
        out.append(f"{i+1:3d} {h['loss'][i]:7.4f} {h['accuracy'][i]:7.4f} {h['val_loss'][i]:8.4f} {h['val_accuracy'][i]:7.4f}" + (" *" if i == b else ""))
    return "\n".join(out)


def table(names):
    E, T = R["eval"], R["ts"]
    out = [f"{'model':19s} {'MAE 1h':>6s} {'RMSE 1h':>7s} {'R2 1h':>6s} | {'MAE 24h':>7s} {'RMSE 24h':>8s} {'R2 24h':>6s} | {'params(24h)':>11s} {'s/ep':>5s} {'ep':>3s}"]
    for n in names:
        a, b = E.get(f"{n}|1"), E.get(f"{n}|24")
        c1 = f"{a['MAE']:6.3f} {a['RMSE']:7.3f} {a['R2']:6.4f}" if a else f"{'-':>6s} {'-':>7s} {'-':>6s}"
        c2 = f"{b['MAE']:7.3f} {b['RMSE']:8.3f} {b['R2']:6.4f}" if b else f"{'-':>7s} {'-':>8s} {'-':>6s}"
        t = T.get(f"{n}|24")
        c3 = f"{t['params']:11,} {t['time_per_epoch']:5.1f} {t['epochs']:3d}" if t else ""
        out.append(f"{n:19s} {c1} | {c2} | {c3}")
    return "\n".join(out)


D, CH, B = R["data"], R["chorales"], R["bach"]
E = R["eval"]
mae = lambda k: E[k]["MAE"]

BULLETS_T1 = f"""- All learned models beat the simple rules: 1 h ahead naive {mae('naive|1'):.3f} -> RNN {mae('RNN|1'):.3f} deg C; 24 h ahead seasonal naive {mae('seasonal naive|24'):.3f} -> deep RNN {mae('deep RNN|24'):.3f}.
- Depth: no gain for 1 h ({mae('deep RNN|1'):.3f} vs {mae('RNN|1'):.3f}), small gain for 24 h ({mae('deep RNN|24'):.3f} vs {mae('RNN|24'):.3f}), at 3x the time per epoch. The linear model (73 params) is close:
  a temperature series is smooth, most information is in the last hours and the same hour yesterday. 24 h models still improving at epoch 30.
- Iterative 24 h forecast with the 1 h model: better for the 1st hour (0.40 vs 0.53) but errors accumulate (3.76 deg C at 24 h, mean {mae('deep RNN iterative|24'):.3f}): worse than direct.
- Test errors are below validation errors for every model, also the linear one: 2016 was an easier year than 2015 (test never used for decisions)."""

BULLETS_T23 = f"""- BN between the layers did not help (1 h {mae('deep RNN + BN|1'):.3f}, 24 h {mae('deep RNN + BN|24'):.3f} vs {mae('deep RNN|1'):.3f} / {mae('deep RNN|24'):.3f}): noisier training (batch statistics differ per batch), early stop after 13-15 epochs.
  In an RNN, BN cannot normalise inside the recurrence, so it helps little (as in the book).
- LN inside the cell: second-best 1 h model ({mae('deep RNN + LN|1'):.3f}), smooth curves; independent of the batch, same in training and inference. The 24 h run jumped in epoch 4
  (val MAE 2.21 -> 3.15) and early stopping kept epoch 3: under-trained ({mae('deep RNN + LN|24'):.3f}). The Python-defined cell is 2.6x slower per epoch.
- LSTM best for 1 h ({mae('LSTM|1'):.3f}), GRU best for 24 h ({mae('GRU|24'):.3f}, R2 {E['GRU|24']['R2']:.4f}), but only 0.02-0.06 deg C better than the deep SimpleRNN: 72-step windows with
  short-range information do not need long-term memory. They have 2.8-3.6x more parameters, are ~3x slower on CPU and start to overfit sooner."""

BULLETS_T4 = """- The horizon matters much more than the model: recurrent models are within 0.05 deg C of each other at 1 h and within 0.16 deg C at 24 h, while the
  24 h error is 4-5x the 1 h error. From temperature alone tomorrow's weather is unknown; the models learn persistence + the daily cycle.
  Next step: add pressure, humidity and wind as input features. Differences below ~0.05 deg C are within run-to-run variation (one seed per model).
- Error per lead time: ~0.5 deg C for the 1st hour, ~2.0 after 12 h, ~2.35 after 24 h. Naive is worst after 12 h (day/night reversed).
- Train/valid/test curves move together (good generalisation); LSTM/GRU 24 h overfit at the end; BN and LN runs are the least stable.
  The 1 h forecast follows the real curve closely; 24 h forecasts get the daily shape right but often miss the level of the next day."""

BULLETS_T5 = f"""- Next-note test accuracy {B['test_acc']:.1%} vs {CH['baseline']['test']:.1%} for "every voice keeps its note". On the {B['frac_changed']:.1%} of notes that change the model gets {B['acc_changed']:.1%} (baseline 0),
  and it keeps {B['acc_same']:.1%} of the held notes: it learned when and where voices move.
- Val accuracy only 4-14 % in epochs 1-4 (train 77-81 %): BN uses running averages at validation (momentum 0.99, only 98 batches/epoch), which need
  a few epochs to catch up (same effect as ResNet in lab 4). Best val loss at epoch 11 (val acc 0.823), then overfitting; early stopping kept epoch 11.
- Temperature: T = 0.8 holds notes 94 % of the time with 13 pitches (monotonous); T = 1.0 is closest to real Bach (holds 84 % vs 81 %, 20 pitches,
  voices in range); T = 1.5 is chaotic (59 % of notes outside the voice's range, voices cross). Each chorale takes ~32 s: the whole sequence is re-read per note."""

rep = Report(os.path.join(HERE, "report_lab5.pdf"))

# ================================================================== Task 1
rep.heading("DAU500 Lab 5 - Recurrent Neural Networks", 13)
rep.text("Alberto Prats | Keras 3.15 / TensorFlow 2.22 (CPU) | code: lab5.ipynb", 7.5, color="0.35")
rep.heading("Task 1 - RNNs and deep RNNs: one-step and multi-step forecasting")
rep.text(f"""Data: Jena climate (2009-2016), air temperature (deg C). Cleaned ({D['n_dup']} duplicated time stamps dropped), averaged to hourly values,
{D['n_missing']} missing hours interpolated: {D['n_hours']:,} values. Split by time: train 2009-2014 ({D['n_train']:,} h), valid 2015 ({D['n_valid']:,}), test 2016 ({D['n_test']:,}).
Standardised with the training mean/std ({D['mu']:.2f} / {D['sd']:.2f} deg C). Input: last 72 h, shape (72, 1).
Targets: next hour (1 output), next 24 h (24 outputs, direct).
Training (all models): MSE loss, Adam lr 1e-3, batch 128, max 30 epochs, early stopping on val_loss (patience 5, best weights restored).
RNN = SimpleRNN(32) -> Dense. Deep RNN = 3 x SimpleRNN(32) (first two return_sequences=True) -> Dense. Errors below: test set, deg C.""")
rep.images(["t1_data.png"], max_width=7.0)
rep.columns([table(["naive", "seasonal naive", "linear", "RNN", "deep RNN", "deep RNN iterative"])], size=6.2)
rep.columns([compact_summary(R["ts"]["RNN|24"]["summary"]) + "\n\n" + compact_summary(R["ts"]["deep RNN|24"]["summary"])
             + "\n\n(1 h models: same layers, Dense(1);\nall per-epoch logs are in lab5.ipynb)",
             ts_log("deep RNN|24", "deep RNN, 24 h ahead (* = best epoch; MAE in deg C)")],
            widths=[0.42, 0.58], size=6.0)
rep.text(BULLETS_T1)

# ================================================================== Tasks 2 + 3
rep.new_page()
rep.heading("Task 2 - Batch Normalization and Layer Normalization in the deep RNN")
rep.text("""BN: a BatchNormalization layer between the recurrent layers (SimpleRNN -> BN -> SimpleRNN -> BN -> SimpleRNN -> Dense), as in the book.
LN: own LNSimpleRNNCell: SimpleRNN pre-activation -> LayerNormalization -> tanh at every time step, wrapped in keras.layers.RNN (3 layers).""")
rep.heading("Task 3 - LSTM and GRU")
rep.text("""Same 3 x 32 architecture with LSTM / GRU layers. Same data, training procedure and early stopping as in task 1.""")
rep.columns([table(["deep RNN", "deep RNN + BN", "deep RNN + LN", "LSTM", "GRU"])], size=6.2)
rep.columns([compact_summary(R["ts"]["deep RNN + BN|24"]["summary"]) + "\n\n" + compact_summary(R["ts"]["deep RNN + LN|24"]["summary"]),
             compact_summary(R["ts"]["LSTM|24"]["summary"]) + "\n\n" + compact_summary(R["ts"]["GRU|24"]["summary"])], widths=[0.5, 0.5], size=6.0)
rep.columns([ts_log("deep RNN + BN|24", "deep RNN + BN, 24 h ahead"), ts_log("deep RNN + LN|24", "deep RNN + LN, 24 h ahead")], widths=[0.5, 0.5], size=5.8)
rep.columns([ts_log("LSTM|24", "LSTM, 24 h ahead"), ts_log("GRU|24", "GRU, 24 h ahead")], widths=[0.5, 0.5], size=5.8)
rep.text(BULLETS_T23)

# ================================================================== Task 4
rep.new_page()
rep.heading("Task 4 - Results: error indicators and histories")
rep.text("""MAE = mean |error|, RMSE = sqrt(mean error^2) (punishes large errors), R2 = 1 - SSE/SST (share of the variance explained);
test set 2016, deg C. 
Histories: MAE per epoch on train (dashed), valid and test; the dotted line is the epoch whose weights were kept (lowest val loss).""")
rep.columns([table(["naive", "seasonal naive", "linear", "RNN", "deep RNN", "deep RNN + BN", "deep RNN + LN", "LSTM", "GRU", "deep RNN iterative"])], size=6.2)
rep.images(["t4_histories.png"])
rep.images(["t4_errors.png"])
rep.text(BULLETS_T4)

# ================================================================== Task 5
rep.new_page()
rep.heading("Task 5 - Generating Bach chorales")
rep.text(f"""JSB chorales: {CH['n_train']} train / {CH['n_valid']} valid / {CH['n_test']} test chorales, {CH['min_len']}-{CH['max_len']} time steps of 4 notes (piano keys {CH['min_note']}-{CH['max_note']}, 0 = silence) -> {CH['n_notes']} classes.
Each chord is written out as 4 consecutive notes ("arpeggio"); windows of 32+1 chords (shift 16) -> input 131 notes, target = input shifted
by one note.
Model (book): Embedding(47, 5) -> 4 causal Conv1D (kernel 2, dilation 1/2/4/8) + BN -> LSTM(256, return_sequences) -> Dense(47, softmax).
Nadam lr 1e-3, batch 32, up to 20 epochs, early stopping (patience 5).
Generation: seed = first 8 chords of a test chorale, then 56 chords sampled note by note with temperature T (0.8, 1.0, 1.5);
WAV files (sine waves, 160 chords/min) in music/.""")
rep.columns([compact_summary(R["bach_summary"]), cls_log(B["history"], "Bach model training log (* = best epoch)")], widths=[0.5, 0.5], size=6.0)
rep.images(["t5_training.png"], max_width=5.5)
rep.images(["t5_chorales.png"])
gs = R["generation"]["stats"]
st = [f"{'':10s} {'keeps note':>10s} {'pitches':>7s} {'out of range':>12s}"] + [
      f"{k:10s} {v['keep']:10.3f} {v['distinct']:7d} {v['out_of_range']:12.3f}" for k, v in gs.items()]
pv = B["per_voice"]
rep.columns([f"""next-note test accuracy  {B['test_acc']:.4f}
baseline (keep the note) {CH['baseline']['test']:.4f}
per voice: """ + ", ".join(f"{k} {v:.3f}" for k, v in pv.items()) + f"""
notes that change ({B['frac_changed']:.1%}): model {B['acc_changed']:.3f}, baseline 0
notes that stay:            model {B['acc_same']:.3f}, baseline 1""", "\n".join(st)], widths=[0.55, 0.45], size=6.2)
rep.text(BULLETS_T5)
rep.close()
print("written report_lab5.pdf,", rep.page, "pages")
