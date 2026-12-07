# Lab 5 – Explained (study notes, NOT for uploading)

What the code does, what my run gave, and how to explain it in the presentation. Numbers from my
run: Keras 3.15 on TensorFlow 2.22, **CPU only**, seed 42. Upload: `lab5.ipynb` + `report_lab5.pdf`
(optionally the WAV files in `music/`).

---

## 1. The big picture in 30 seconds

- **Data (tasks 1-4):** real weather data, Jena climate 2009-2016, **hourly air temperature**.
  Train 2009-2014, valid 2015, test 2016. Input = last **72 h**, forecast the **next hour** and the
  **next 24 h**.
- **Task 1:** RNN 0.385 °C / deep RNN 0.401 °C MAE one hour ahead (naive: 0.655). 24 h ahead: deep
  RNN 1.864 °C ("same as yesterday": 2.452). Iterating the 1 h model 24 times is worse (2.678).
- **Task 2:** BN between layers did not help (0.425 / 1.921). LN inside the cell: good for 1 h (0.390),
  unlucky 24 h run (1.968, stopped too early after an unstable epoch).
- **Task 3:** **LSTM best for 1 h (0.379 °C)**, **GRU best for 24 h (1.806 °C, R² 0.9125)**, but only
  0.02-0.06 °C better than a plain deep RNN.
- **Task 4:** the **horizon matters much more than the model**: all recurrent models are within
  0.05 °C of each other at 1 h; the 24 h error is 4-5× larger. Error grows with lead time.
- **Task 5:** Bach chorales: Conv1D (dilated) + LSTM predicts the next note with **81.6 %** test
  accuracy (baseline "hold the note" 76.5 %), and generates new chorales; **temperature 1.0** gives
  the most Bach-like result.

**Takeaway for the teacher:** *an RNN reads a sequence step by step and keeps a memory; for a smooth
series with short-range patterns even a simple RNN (or a linear model) is close to the best, and the
fancier tricks (BN, LN, LSTM, GRU) give small gains. The real limit is the information in the input,
not the architecture. For music, the sequence model learns when voices move, and sampling with a
temperature controls how adventurous the generated music is.*

---

## 2. Concepts you need

### Recurrent neuron / SimpleRNN
- At every time step t: `h_t = tanh(W_x x_t + W_h h_{t-1} + b)`. The hidden state h is the memory;
  the same weights are used at every step (weight sharing over time, like convolution over space).
- Input shape of a Keras RNN: `(batch, time steps, features)` → mine `(batch, 72, 1)`.
- `SimpleRNN(32)`: 32 units; params = 32·1 + 32·32 + 32 = **1,088** (input, recurrent, bias). ✔ in the summary.
- `return_sequences=True` returns h_t for **every** step (needed when another RNN layer follows);
  otherwise only the last h (sequence-to-vector).
- **Training:** backpropagation through time (BPTT): unroll the network over the 72 steps.
  Problems: vanishing/exploding gradients over long sequences, hence tanh (saturating, bounded) and
  gated cells.

### Deep RNN
- Stack recurrent layers; all but the last use `return_sequences=True`. More capacity, 3× slower here.

### Forecasting multiple steps
- **Direct (seq-to-vector):** a Dense(24) on the last state outputs all 24 hours at once (what I did).
- **Iterative:** predict 1 h, append it to the input, repeat 24 times. Errors accumulate because the
  model sees its own mistakes as input (and never saw such inputs in training).
- (Book also shows **seq-to-seq**: predict the next 24 values at *every* time step, more training signal.
  Not done here.)

### Baselines (always compute them!)
- **Naive** = last value. **Seasonal naive** = same hour yesterday. A model is only useful if it beats them.

### Error indicators
- **MAE** = mean |error| (in °C, easy to explain). **RMSE** = √mean(error²): punishes large errors
  more, always ≥ MAE. **R²** = 1 − SSE/SST: share of the variance explained (1 = perfect).
- MAPE is a bad idea for temperatures (division by values near 0 °C), so I did not use it.

### Batch Normalization in RNNs
- BN normalises each feature over the **batch** (here also over the time steps). It can't easily be
  used inside the recurrence (statistics would differ per time step), so it goes **between** layers.
  Training uses batch stats (noisy), inference uses running averages → behaviour differs. In RNNs it
  usually helps little (book says the same).

### Layer Normalization
- Normalises each **sample** over its features (here the 32 units) at every time step. Independent of
  the batch → same in training and inference, works inside the recurrence. My `LNSimpleRNNCell`
  (from the book): SimpleRNNCell without activation → LayerNormalization → tanh. Wrapped in
  `keras.layers.RNN`. Slower (Python cell, no fused kernel): 11 s vs 4 s per epoch.

### LSTM
- Two states: **long-term c** and **short-term h**. Gates (sigmoid, 0..1):
  **forget** (what to erase from c), **input** (what to add), **output** (what of c to output).
  c is updated by *addition* → gradients flow over long sequences.
- Params per layer = 4 × (units·(inputs + units) + units) → LSTM(32) on 1 input = 4 352 ✔.

### GRU
- Simplified LSTM: one state, **update gate** (forget + input in one), **reset gate**. 3 weight blocks
  instead of 4 → fewer params (GRU(32) on 1 input = 3 360 in Keras 3, with the extra reset bias), often
  as good as LSTM.

### Task 5 concepts
- **Embedding:** a learned vector per class (note) instead of one-hot. 47 classes → 5 numbers.
- **Causal Conv1D:** padding only on the left → output at t sees only inputs ≤ t (no peeking ahead).
- **Dilation** 1, 2, 4, 8 (WaveNet): kernel 2 skips 1, 2, 4… inputs → receptive field doubles per
  layer (16 notes = 4 chords after 4 layers) cheaply.
- **"Arpeggio" trick:** flatten each chord into 4 notes; model predicts one note at a time and can
  condition each note on the notes of the same chord already chosen.
- **Temperature sampling:** `p' ∝ exp(log p / T)`. T < 1 sharpens (safe, repetitive), T > 1 flattens
  (random). Argmax (T → 0) tends to loop.

---

## 3. Results, task by task

### Data
- 420,551 raw rows (10 min); 327 duplicated time stamps dropped; resampled to hourly means; 88
  missing hours interpolated → 70,128 hourly values. Train 52,584 h / valid 8,760 / test 8,784.
- Standardised with train mean 9.18 °C, std 8.53 °C. Windows: train 52,489 / valid 8,665 / test 8,689.
- Split by **time**, never shuffle before splitting (would leak the future).

### Task 1 (test MAE °C)
| model | 1 h | 24 h | params (24 h) | s/epoch |
|---|---|---|---|---|
| naive | 0.655 | 3.203 | – | – |
| seasonal naive | 2.451 | 2.452 | – | – |
| linear | 0.414 | 1.935 | 1,752 | 0.2 |
| RNN (1 × 32) | 0.385 | 1.888 | 1,880 | 1.3 |
| deep RNN (3 × 32) | 0.401 | 1.864 | 6,040 | 4.1 |
| deep RNN iterative | – | 2.678 | – | – |

- Linear/RNN/deep RNN 24 h models were **still improving at epoch 30** (best = 30). More epochs → a bit better.
- Iterative: 0.40 °C at 1 h (better than direct 0.53) but **3.76 °C at 24 h** (direct 2.35).
- **Test < valid for every model**, incl. linear (deep RNN 24 h: 1.86 test vs 2.09 valid): 2016 was
  easier than 2015. Not leakage: the test set was never used for decisions (the per-epoch test curve
  is only for the plots).

### Task 2
| | 1 h | 24 h | epochs (1 h / 24 h) |
|---|---|---|---|
| deep RNN | 0.401 | 1.864 | 25 / 30 |
| + BN | 0.425 | 1.921 | 15 / 13 |
| + LN | 0.390 | 1.968 | 25 / 8 |
- BN: noisier curves (24 h val MAE jumps 2.19 ↔ 2.41), 1 h train MAE > val MAE (batch stats noise).
- LN 24 h: epoch 4 jump (val MAE 2.21 → 3.15), early stopping (patience 5) stopped at 8 and kept
  epoch 3 → under-trained. Honest answer: one seed, a longer patience or lower lr would probably fix it.

### Task 3
| | 1 h | 24 h | RMSE 24 h | R² 24 h | params | s/epoch |
|---|---|---|---|---|---|---|
| LSTM | **0.379** | 1.862 | 2.469 | 0.9082 | 21,784 | 12.4 |
| GRU | 0.402 | **1.806** | 2.411 | 0.9125 | 16,824 | 14.8 |
- LSTM 24 h overfits at the end: train MAE down to 1.77, test up from 1.84 to 1.91; kept epoch 18.

### Task 4
- Error per lead time (24 h models): ~0.5 °C at 1 h → ~2.0 at 12 h → ~2.35 at 24 h.
  Naive peaks at 4.3 °C at 12 h (day ↔ night) and equals seasonal naive at 24 h.
- Example week (July 2016): 1 h forecast almost on top of the real curve; 24 h forecasts get the
  daily shape but miss the level of the next day (weather changes).
- Why all models are close: the input is only temperature. Tomorrow's weather (fronts, clouds) is not
  in the last 72 h of temperature. **Improvement: add pressure, humidity, wind (multivariate input).**

### Task 5 (Bach)
- 229/76/77 chorales, 100-640 steps, notes 36-81 + silence = 47 classes. Windows: 3,111 train,
  1,039 valid, 1,067 test (131 notes each).
- Model: 396,810 params (LSTM 361 k of them). 6.3 s/epoch. Stopped at epoch 16, kept epoch 11
  (val loss 0.613, val acc 0.823).
- **Test accuracy 81.6 %** vs baseline 76.5 %. On the 23.5 % of notes that change: **40.7 %** right
  (baseline 0 %); on held notes 95.4 %. Per voice 0.80-0.84.
- **Val accuracy 4-14 % in epochs 1-4** (train already 77-81 %): BN running averages (momentum 0.99)
  lag behind with only 98 batches/epoch. Normal from epoch 7. Same effect as ResNet in lab 4.
- Generation (seed = 8 chords of test chorale #2, 56 new chords, ~32 s each):

| | holds note | pitches | out of voice range |
|---|---|---|---|
| original | 0.806 | 20 | 0.000 |
| T = 0.8 | 0.936 | 13 | 0.000 |
| T = 1.0 | 0.841 | 20 | 0.018 |
| T = 1.5 | 0.668 | 27 | 0.594 |
- T = 0.8 monotonous (long held chords); **T = 1.0 closest to real Bach**; T = 1.5 chaotic, voices cross.
- I did not listen to the WAVs myself (Claude can't). **Listen before the presentation** and
  adjust the description if needed.

---

## 4. Assignment checklist

| requirement | where | ✔ |
|---|---|---|
| T1: time series with continuous labels (create or download) | Jena climate temperature, nb 1.1 | ✔ |
| T1: RNN + deep RNN, one-step ahead | nb 1.5 (`RNN|1`, `deep RNN|1`) | ✔ |
| T1: RNN + deep RNN, multi-step ahead | nb 1.5 (24 outputs) + 1.6 iterative | ✔ |
| T2: batch normalization in the deep RNN | `deep RNN + BN` | ✔ |
| T2: layer normalization in the deep RNN | `LNSimpleRNNCell`, `deep RNN + LN` | ✔ |
| T3: LSTM and GRU on the same problem | nb task 3 | ✔ |
| T4: error indicators | MAE, RMSE, R² table (nb 4.1) + MAE per lead time | ✔ |
| T4: plot training and testing histories | `t4_histories.png` (train/valid/test MAE per epoch) | ✔ |
| T5: download + unzip chorales | `get_file(..., extract=True)` | ✔ |
| T5: model (recurrent/conv/both) predicting the next time step | Conv1D + LSTM, nb 5.3 | ✔ |
| T5: generate Bach-like music one note at a time | `generate_chorale`, WAVs in `music/` | ✔ |
| Report: plots, model summaries, per-epoch logs | `report_lab5.pdf` (4 pages) | ✔ |

---

## 5. Likely teacher questions

- **Why not shuffle before splitting?** The model would train on the future of the test period →
  too optimistic. Inside the training set, shuffling windows is fine (each window is independent).
- **Why standardise?** tanh saturates for large inputs; small centred values train better.
- **Why is the linear model so good?** Temperature is smooth; a weighted sum of the last values plus
  the value 24 h ago captures most of it. RNNs add non-linearity (e.g. different behaviour by day/night).
- **Why is test better than validation?** 2016 was an easier year; it holds for every model, even the
  linear one and the test set was never used for choices.
- **Direct vs iterative?** Iterative accumulates errors (fed its own predictions), direct is trained
  for each horizon. Iterative is better only for the first hour (it is a 1 h specialist).
- **Why didn't BN help?** It can only sit between layers in an RNN; batch statistics add noise, and
  training/inference behave differently. LN is the usual choice for RNNs (and Transformers).
- **Why are LSTM/GRU only slightly better?** Their advantage is long-term memory; 72 steps with
  short-range patterns doesn't need it. They'd shine with much longer sequences.
- **LSTM vs GRU?** GRU: one state, 2 gates, fewer params, similar accuracy (here: better for 24 h).
- **How would you improve the forecast?** Multivariate input (pressure, humidity, wind), longer
  training / LR schedule, several seeds, seq-to-seq training, Conv1D front-end (WaveNet).
- **What does the accuracy of 81.6 % mean for music?** Most notes are held, so 76.5 % is free; the
  model's real skill is the 40.7 % on notes that change.
- **What does temperature do?** Rescales the log-probabilities before sampling; low = safe and
  repetitive, high = random. T = 1 samples from the model's own distribution.
- **Why is generation slow?** The whole sequence is re-processed for each note (224 forward passes on
  up to 256 notes). A stateful RNN would process only the new note.
- **Why is val accuracy ~4 % in the first epochs?** BN running statistics, see above.

---

## 6. Files

| file | what |
|---|---|
| `lab5.ipynb` | code, outputs, observations per task (upload) |
| `report_lab5.pdf` | 4-page report (upload) |
| `make_report.py` | rebuilds the report from `results.json` + `figures/` |
| `results.json` | all numbers, histories, model summaries, generated chords |
| `figures/` | `t1_data`, `t4_histories`, `t4_errors`, `t5_training`, `t5_chorales` |
| `music/` | `original_test2.wav`, `generated_T0.8/1.0/1.5.wav` (16 kHz, ~24 s each) |

**Data notes:** both datasets are downloaded by `keras.utils.get_file` into `~/.keras/datasets`
(Jena 13.6 MB from TF storage; chorales from the book's GitHub). Full run ≈ 40 min on CPU.
