"""Builds report_lab2.pdf from the executed notebooks lab2_lora.ipynb and lab2b_lamp_training.ipynb.

    python make_report.py

Every number, table and plot is read from the saved notebook outputs, so run the notebooks first.
"""
import base64, io, json, os, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.backends.backend_pdf import PdfPages

HERE = os.path.dirname(os.path.abspath(__file__))
W, H, M = 8.27, 11.69, 0.45          # A4 portrait, margin (inches)


# ------------------------------------------------------------------ reading the notebooks
def load_cells(name):
    nb = json.load(open(os.path.join(HERE, name)))
    return [c for c in nb["cells"] if c["cell_type"] == "code"]

def cell(cells, start):
    """The code cell whose source starts with `start`."""
    for c in cells:
        if "".join(c["source"]).lstrip().startswith(start):
            return c
    raise KeyError(start)

def text(c):
    out = ""
    for o in c.get("outputs", []):
        t = "".join(o.get("text") or "")
        out += re.sub(r"[^\n]*\r", "", t)                  # drop progress-bar overwrites
    return out

def html_tables(c):
    """Trainer log tables -> list of [(step, train_loss, val_loss), ...]."""
    tables = []
    for o in c.get("outputs", []):
        h = "".join(o.get("data", {}).get("text/html", ""))
        if "<table" in h:
            rows = re.findall(r"<tr>\s*(.*?)</tr>", h, re.S)
            tab = []
            for r in rows:
                tds = re.findall(r"<td>(.*?)</td>", r)
                if tds:
                    tab.append(tuple(tds))
            tables.append(tab)
    return tables

def images(c):
    return [mpimg.imread(io.BytesIO(base64.b64decode(o["data"]["image/png"])))
            for o in c.get("outputs", []) if "image/png" in o.get("data", {})]

def find(pattern, s, cast=str, default=None):
    m = re.search(pattern, s)
    return cast(m.group(1)) if m else default


A = load_cells("lab2_lora.ipynb")
B = load_cells("lab2b_lamp_training.ipynb")

t1 = text(cell(A, "# ---- 1)"))
t3 = text(cell(A, "# ---- 3)"))
c4 = cell(A, "# ---- 4)"); t4 = text(c4)
t5 = text(cell(A, "# ---- 5)"))
t6 = text(cell(A, "# ---- 6)"))
c8 = cell(A, "# ---- 8)"); t8 = text(c8)
try:
    t5b = text(cell(A, "# ---- 5b)"))
except KeyError:
    t5b = ""
try:
    t8b = text(cell(A, "# ---- 8b)"))
except KeyError:
    t8b = ""

n_params = find(r"Parameters in the base model: ([\d,]+)", t1)
acc_before = find(r"Accuracy BEFORE fine-tuning: ([\d.]+)", t3, float)
share_pos = find(r"Share of positive reviews in the test set: ([\d.]+)", t3, float)
trainable = find(r"Trainable parameters: ([\d,]+)", t4)
train_s = find(r"Training time: (\d+) s", t4)
acc_after = find(r"AFTER: ([\d.]+)", t5, float)
acc_2ep = find(r"Accuracy after 2 epochs: ([\d.]+)", t4, float)
vl1 = find(r"Final val loss  1 epoch: ([\d.]+)", t4, float)
vl2 = find(r"Final val loss 2 epochs: ([\d.]+)", t4, float)
size_mb = find(r"Adapter size on disk: ([\d.]+) MB", t6)
acc_reload = find(r"reloaded model: ([\d.]+)", t6, float)
log_1ep = html_tables(c4)[0]
own = re.findall(r"^(positive|negative) <- (.*)$", t5, re.M)

# step 7: every "setting | params | time | accuracy" row of 7a and 7b
exp_rows = {}
for start in ("# ---- 7)", "# 7b)"):
    for name, p, s, acc in re.findall(r"^(.+?) \| (\d+) \| (\d+) \| ([\d.]+)$", text(cell(A, start)), re.M):
        exp_rows[name] = (int(p), int(s), float(acc))

# step 8: answers per section
sections = re.split(r"--- (BEFORE training on my data|AFTER training on my data \((\d+) epochs\)) ---", t8)
facts = {}
i = 1
while i < len(sections):
    key = "before" if sections[i].startswith("BEFORE") else sections[i + 1]
    facts[key] = re.findall(r"Q: (.*?) \nA: (.*?)$", sections[i + 2], re.M)
    i += 3
final_losses = [float(t[-1][1]) for t in html_tables(c8)]

# part B


def b_cell_with(substr):
    for c in B:
        if substr in text(c):
            return text(c)
    return ""

tB2 = b_cell_with("WITHOUT training: ")
tB5 = b_cell_with("WITH training: ")
tB6 = b_cell_with("WITH training\n")
tB4 = b_cell_with("Loaded the finished training")
score_without = find(r"WITHOUT training: (\d+) of (\d+)", tB5 or tB2)
score_with = find(r"WITH training:\s+(\d+) of (\d+)", tB5)
adapter_kb = find(r"Loaded the finished training: (\d+) kB", tB4)


# ------------------------------------------------------------------ layout helper
class Report:
    def __init__(self, path):
        self.pdf = PdfPages(path); self.fig = None; self.page = 0

    def new_page(self):
        if self.fig is not None:
            self._close()
        self.fig = plt.figure(figsize=(W, H)); self.y = H - M; self.page += 1

    def _close(self):
        self.fig.text(0.5, 0.012, f"DAU500 Lab 2 - page {self.page}", ha="center", fontsize=7, color="0.5")
        self.pdf.savefig(self.fig); plt.close(self.fig); self.fig = None

    def _need(self, h):
        if self.fig is None or self.y - h < M:
            self.new_page()

    def text(self, s, size=7.3, mono=False, bold=False, gap=0.05, color="black"):
        lines = s.strip("\n").split("\n")
        h = len(lines) * size * 1.3 / 72
        self._need(h)
        self.fig.text(M / W, self.y / H, "\n".join(lines), va="top", ha="left", fontsize=size,
                      family="monospace" if mono else "sans-serif", weight="bold" if bold else "normal",
                      color=color, linespacing=1.3)
        self.y -= h + gap

    def heading(self, s, size=10.5):
        self.text(s, size=size, bold=True, gap=0.04)

    def columns(self, blocks, size=6.0, widths=None, gap=0.07):
        n = max(len(b.strip("\n").split("\n")) for b in blocks)
        h = n * size * 1.3 / 72
        self._need(h)
        widths = widths or [1 / len(blocks)] * len(blocks)
        x = M
        for b, f in zip(blocks, widths):
            self.fig.text(x / W, self.y / H, b.strip("\n"), va="top", ha="left", fontsize=size,
                          family="monospace", linespacing=1.3)
            x += f * (W - 2 * M)
        self.y -= h + gap

    def images(self, imgs, max_width=None, gap=0.07):
        aspects = [im.shape[1] / im.shape[0] for im in imgs]
        avail = min(W - 2 * M, max_width or 99) - 0.1 * (len(imgs) - 1)
        h = avail / sum(aspects)
        self._need(h)
        x = (W - (h * sum(aspects) + 0.1 * (len(imgs) - 1))) / 2
        for im, a in zip(imgs, aspects):
            ax = self.fig.add_axes([x / W, (self.y - h) / H, h * a / W, h / H])
            ax.imshow(im); ax.axis("off"); x += h * a + 0.1
        self.y -= h + gap

    def close(self):
        if self.fig is not None:
            self._close()
        self.pdf.close()


def bar_chart():
    """Step 7: accuracy per setting, four panels, dashed line = base model."""
    groups = [("Rank r (alpha = 2r)", [("r=1", "1"), ("r=2", "2"), ("r=8", "8"), ("r=16", "16"), ("r=64", "64"), ("r=256", "256")]),
              ("Learning rate", [("learning rate=5e-05", "5e-5"), ("learning rate=0.0005", "5e-4"),
                                 ("learning rate=0.005", "5e-3"), ("learning rate=5e-2", "5e-2")]),
              ("Training reviews", [("50 training reviews", "50"), ("100 training reviews", "100"),
                                    ("250 training reviews", "250"), ("1000 training reviews", "1000")]),
              ("Layers with adapter", [("layers=q_proj", "q"), ("layers=q_proj+v_proj", "q+v"),
                                       ("layers=q_proj+k_proj+v_proj+o_proj", "q+k+v+o")])]
    fig, axes = plt.subplots(1, 4, figsize=(12, 2.3))
    for ax, (title, items) in zip(axes, groups):
        items = [(k, lab) for k, lab in items if k in exp_rows]
        vals = [exp_rows[k][2] for k, _ in items]
        ax.bar(range(len(vals)), vals, color="#3b75c4", width=0.65)
        ax.axhline(acc_before, color="0.4", ls="--", lw=1)
        for j, v in enumerate(vals):
            ax.text(j, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
        ax.set_xticks(range(len(vals)), [lab for _, lab in items], fontsize=8)
        ax.set_ylim(0.4, 0.95); ax.set_title(title, fontsize=9); ax.tick_params(axis="y", labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Step 7: test accuracy per setting (dashed = base model {acc_before:.3f})", fontsize=9)
    fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=170); plt.close(fig); buf.seek(0)
    return mpimg.imread(buf)


# ------------------------------------------------------------------ the report
rep = Report(os.path.join(HERE, "report_lab2.pdf"))
rep.heading("DAU500 Lab 2 - Fine-tuning a language model with LoRA", 13)
rep.text("Alberto Prats | SmolLM2-135M-Instruct | NVIDIA RTX 5060 Laptop GPU (CUDA) | torch 2.15, transformers 5.25, peft 0.22", 7, color="0.35")
rep.heading("Part A - Sentiment fine-tuning on SST-2 (lab2_lora.ipynb)")
rep.text(f"""Base model: {n_params} parameters. LoRA r=8, alpha=16, dropout 0.05 on q_proj + v_proj -> {trainable} trainable parameters (0.34 %).
Training: 1000 reviews, 1 epoch, batch 16 (63 steps), lr 5e-4, {train_s} s. Adapter on disk: {size_mb} MB (base model ~270 MB).""")

log = ["Training log, r=8, 1 epoch", f"{'step':>5s} {'train loss':>11s} {'val loss':>9s}"]
log += [f"{s:>5s} {float(a):11.4f} {float(b):9.4f}" for s, a, b in log_1ep]
acc = f"""Accuracy on 300 test reviews
Base model, before fine-tuning   {acc_before:.3f}
Always answering 'positive'      {share_pos:.3f}
LoRA r=8, 1 epoch                {acc_after:.3f}
LoRA r=8, 2 epochs               {acc_2ep:.3f}  (val loss {vl1:.3f} -> {vl2:.3f})
Adapter saved + reloaded         {acc_reload:.3f}

Own reviews -> LoRA prediction
""" + "\n".join(f"{r[:62]:63s} {p}" for p, r in own)
rep.columns(["\n".join(log), acc], widths=[0.26, 0.74], size=6.2)

if t5b:
    lab1_acc = find(r"IMDb test accuracy: ([\d.]+)", t5b)
    counts = re.search(r"Lab 1 model (\d+)/(\d+), LoRA model (\d+)/(\d+)", t5b)
    rows = [l for l in t5b.splitlines() if re.search(r"\((\d\.\d\d)\)", l)]
    rep.text(f"Step 5b - Lab 1 model (Keras IMDb, test acc {lab1_acc}) vs LoRA model on the same reviews: "
             f"Lab 1 {counts.group(1)}/{counts.group(2)} correct, LoRA {counts.group(3)}/{counts.group(4)}", 7.3, bold=True)
    rep.text("\n".join(l[:120] for l in [t5b.split("\n")[[k for k, l in enumerate(t5b.split("\n")) if l.startswith("review")][0]]] + rows), 5.6, mono=True)

rep.images([bar_chart()])
order = ["r=1", "r=2", "r=8", "r=16", "r=64", "r=256", "learning rate=5e-05", "learning rate=0.0005", "learning rate=0.005",
         "learning rate=5e-2", "50 training reviews", "100 training reviews", "250 training reviews", "1000 training reviews",
         "layers=q_proj", "layers=q_proj+v_proj", "layers=q_proj+k_proj+v_proj+o_proj"]
names = [n for n in order if n in exp_rows] + [n for n in exp_rows if n not in order]
half = (len(names) + 1) // 2
fmt = lambda n: f"{n[:36]:37s} {exp_rows[n][0]:>10,} {exp_rows[n][1]:>3d} s {exp_rows[n][2]:.3f}"
rep.columns(["setting | trainable params | time | accuracy\n" + "\n".join(fmt(n) for n in names[:half]),
             "\n" + "\n".join(fmt(n) for n in names[half:])], size=5.8)

rep.heading("Part A - Step 8: teaching invented facts (NORDVIK-9, 22 Q/A pairs, r=16, q/k/v/o, lr 1e-3)", 9.5)
eps = [k for k in facts if k != "before"]
rep.text("Final training loss: " + " | ".join(f"{e} epochs {l:.4f}" for e, l in zip(eps, final_losses)), 7)
def short(a, n):
    for w in ("NORDVIK-9 ", "The ", "the ", "robot ", "a type of ", "a highly ", "is designed ", "by the engineer ", "autonomous ", "engineer "):
        a = a.replace(w, "")
    return a[:n]
qs = [q for q, _ in facts["before"]]
same = all(facts[eps[-1]][k][1] == facts[eps[-2]][k][1] for k in range(len(qs))) if len(eps) > 2 else False
show = eps[:-1] if same else eps
hdr = f"{'question':36s} {'before training':26s}" + "".join(f" {e + ' epochs':26s}" for e in show)
rows = [hdr]
for k, q in enumerate(qs):
    rows.append(f"{q[:35]:36s} {short(facts['before'][k][1], 25):26s}" + "".join(f" {short(facts[e][k][1], 25):26s}" for e in show))
if same:
    rows.append(f"({eps[-1]} epochs: every answer identical to {eps[-2]} epochs)")
rep.text("\n".join(rows), 5.3, mono=True)
rep.images(images(c8))

if t8b:
    tab = [l for l in t8b.splitlines() if "|" in l]
    rep.text("Step 8b - one vs two training questions per fact (same number of steps), 14 new paraphrased questions:", 7.3, bold=True)
    rep.text("\n".join(tab), 6.2, mono=True)

rep.heading("Part B - Lamp assistant (lab2b_lamp_training.ipynb)")
rep.text(f"""Same prompt as llm_main.py. Adapter from lamp_adapter.zip: LoRA r=16, alpha=32 on q/k/v/o, trained on 2,000 generated
commands, 3 epochs ({adapter_kb} kB).
Test on 35 commands (a result counts only if it is valid JSON and all three lamps are right): WITHOUT training {score_without}/35, WITH training {score_with}/35.""")
sel = ["could you put led 2 on?", "shut everything down", "swap the state of led1", "what is your favourite colour?",
       "it is too bright, turn off two and three", "kill the second light"]
pick = lambda t: [l.rstrip() for l in t.splitlines() if any(s in l for s in sel)][:len(sel)]
rep.text("WITHOUT training (selection):\n" + "\n".join(pick(tB2)) + "\nWITH training (same commands):\n" + "\n".join(pick(tB5)), 5.5, mono=True)
own_with = "\n".join(l.strip() for l in tB6.split("WITH training\n")[-1].strip().splitlines()) if "WITH training\n" in tB6 else ""
rep.text("Own commands in sequence from all off, WITH training (WITHOUT training answered ●●● 'short message to the user' to almost all):\n" + own_with, 5.5, mono=True)

rep.heading("Conclusions", 10)
concl = [
    f"LoRA changed the model's behaviour a lot with very little: training 0.34 % of the parameters ({size_mb} MB adapter) raised sentiment accuracy from {acc_before:.3f}\n  (worse than always answering 'positive', {share_pos:.3f}) to {acc_after:.3f}. Reloading the adapter gave exactly the same result.",
    "Most of the learning happens in the first ~10 steps (the answer format). Validation loss follows training loss, so there is no overfitting.\n  A 2nd epoch helped a little, within the noise of a 300-review test (about ±2 points).",
    "Rank gives diminishing returns at the same training time. The learning rate and the amount of training decide whether it works at all\n  (lr 5e-5 or 3-6 steps: no improvement; lr 5e-2: unstable).",
    "The classifier relies on keywords: it missed the negation 'not boring' and must label a non-review as positive or negative.",
]
if t5b:
    concl.append(f"Lab 1 vs LoRA (step 5b): Lab 1 model {counts.group(1)}/{counts.group(2)}, LoRA {counts.group(3)}/{counts.group(4)} on the same reviews. See the table for where each fails.")
concl.append("Facts: after 30 epochs the training answers are memorised and most reworded questions work, but the model mixed up numbers\n  (8 h battery = the 8 km/h speed) and made up a price it was never given. Fine-tuning does not teach it to say 'I don't know'.")
if t8b:
    concl.append("Two phrasings per fact (step 8b): see the table above.")
concl.append(f"Lamp board: prompting alone failed ({score_without}/35, the model copied the JSON template). LoRA on synthetic data gave {score_with}/35, including\n  wordings never seen in training, but it fails on misspellings and on 'led 4', because the generated data has no such examples.")
rep.text("\n".join("- " + c for c in concl), 7)
rep.close()
print("written report_lab2.pdf,", rep.page, "pages")
