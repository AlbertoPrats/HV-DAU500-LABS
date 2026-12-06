# Lab 2 – Explained (study notes, NOT for uploading)

These notes explain what the code does, what the results were in my run, and how to interpret
them. The numbers below are from my own run (RTX 5060 Laptop GPU, torch 2.15, transformers 5.25,
peft 0.22). The upload file is `report_lab2.pdf`.

---

## 1. The big picture in 30 seconds

- **Base model:** SmolLM2‑135M‑Instruct, a tiny chat LLM with 134.5 M parameters (30 transformer
  layers, hidden size 576). It is a *causal language model*: it only predicts the next token.
- **Fine-tuning:** train an already trained model a little more on a specific task.
- **LoRA (Low-Rank Adaptation):** instead of changing the big weight matrices, freeze them and
  learn a small *correction* next to some of them. Only the correction is trained and saved.
- **Part A (lab2_lora):** teach the model sentiment classification (SST‑2 movie reviews), run
  experiments on the LoRA settings, and teach it invented facts.
- **Part B (lab2b_lamp):** a pre-trained LoRA adapter makes the tiny model follow a strict JSON
  output format for controlling three LEDs. Accuracy went from 8/35 to 35/35.

**One-sentence takeaway for the teacher:** *LoRA lets you change a model's behaviour a lot by
training about 0.3 % of its parameters and storing about 2 MB, but what it learns is limited by
the data you give it (format, wording, facts), and it does not add real understanding.*

---

## 2. How LoRA works

A linear layer computes `y = W x`, where `W` is a big matrix (e.g. 576×576 for `q_proj`).
LoRA keeps `W` frozen and adds a low-rank update:

```
y = W x + (alpha / r) · B A x
        A: r × d_in   (initialised randomly)
        B: d_out × r  (initialised to ZERO, so at the start the model is unchanged)
```

- `r` (rank) is the "width" of the bottleneck. With r = 8, a 576×576 update (331,776 numbers)
  is replaced by A (8×576) + B (576×8) = 9,216 numbers.
- `lora_alpha / r` scales the update. In the rank experiment `alpha = 2r` keeps that scale
  constant, so only the capacity changes, not the effective step size.
- `lora_dropout = 0.05` is dropout on the LoRA path (a little regularisation).
- `target_modules` chooses which matrices get an adapter. `q_proj, k_proj, v_proj, o_proj` are
  the query, key, value and output projections of the self-attention.
- **Why it works:** the change a task needs is assumed to be "low rank". It lives in a few
  directions of the weight space, so a small matrix product can express it.

**Checking the parameter count (460,800 for r = 8 on q + v):**
SmolLM2 uses grouped-query attention: q is 576→576 but k and v are 576→192 (3 KV heads × 64).
- q_proj: 8·576 + 576·8 = 9,216
- v_proj: 8·576 + 192·8 = 6,144
- per layer 15,360 × 30 layers = **460,800** ✔ (0.34 % of 134.5 M)

**Adapter size:** 460,800 float32 numbers × 4 bytes ≈ **1.84 MB**. The saved file is 1.87 MB,
because of the config/README. The base model is about 270 MB, so the adapter is about 150× smaller.
For the lamp adapter: r = 16 on q,k,v,o gives 1,843,200 params. It is stored in 16-bit, which
gives about 3.6 MB (3630 kB).

**Merging:** `merge_and_unload()` computes `W' = W + (alpha/r)·BA` once. Then inference costs
exactly the same as the base model, with no extra latency.

### How the training loss is computed (`encode_pair`)
The prompt (chat template + question) gets label `-100`, so the loss ignores it. Only the
**answer tokens** + EOS give loss. The model is not trained to reproduce the question, only to
answer it. The EOS token teaches it to *stop* after the answer.

### How accuracy is measured (`predict_sentiment`)
No text is generated. The code looks at the logits for the **next token** after the prompt and
compares only two numbers: the score of the first token of "negative" and of "positive". The
larger one wins. Consequences:
- The model is *forced* to pick one of the two labels, even for "The bus leaves at eight."
- This measures what the model "prefers", even if free generation would write something else.

---

## 3. Part A – step by step, results and interpretation

### Step 1 – Talking to the base model
| Question | Answer (summary) | Observation |
|---|---|---|
| Capital of France | Paris | correct |
| Mona Lisa | Leonardo da Vinci, + extra claims | correct core, then rambles with dubious claims ("father of modern painting") |
| 12 × 7 | "12·7 = 84" then "84 + 7 = 91" | invents an extra step and gives a wrong final answer. Small models are weak at reasoning |
| Largest planet | Jupiter, 142,984 km | correct |
| What I ate for breakfast | refuses, with a strange reason ("designed to provide information about food") | it does refuse, but the explanation is made up |
| Football last week | says it cannot provide that | no knowledge of recent events (training cutoff) |
| ¿Capital de España? (Spanish) | Madrid, answered **in English**. "southern part", "over 20 million people" are **wrong** | understands Spanish a bit, but answers in English and hallucinates details |

**max_new_tokens:** with 10 the answer is cut mid-sentence. With 60 and 200 the answer is
**identical**: the model emits EOS when it is done, so `max_new_tokens` is only an upper limit.
(The Mona Lisa / Madrid answers *were* cut at 60. Those would go on longer.)

### Step 2 – Data
SST-2 sentences are pieces of real reviews ("soulful and", "be fruitful"). Some labels are
debatable, e.g. "the campy results make mel brooks' borscht belt schtick look sophisticated" is
labelled positive (it is really an insult to the film). Noisy labels put a ceiling on accuracy.

### Step 3 – Base model before fine-tuning
- Accuracy **0.477**, share of positives **0.523** → it is **worse than always saying
  "positive"**. It answers "negative" for almost everything (free text: "This review is
  negative.").
- So the base model does not really solve the task. It has a bias towards one label.

### Step 4 – LoRA fine-tuning (r = 8, 1 epoch, 1000 reviews, 63 steps of batch 16)
- Trainable parameters: **460,800 of 134,515,008 (0.34 %)**. Training time: 22 s for the first run,
  then about 13 s for identical later runs (the first run is slower, probably GPU warm-up).
- Loss curve: training loss drops from about 1.6 to about 0.4 in the **first ~10 steps**. That is
  where the model learns the most: it learns the *format* (answer one word, "positive"/"negative",
  then EOS). After that it only refines slowly (≈0.12–0.2).
- Validation loss follows training loss (0.375 → 0.169) and **levels off** at the end (0.1696 →
  0.1694 over the last steps). There is **no overfitting**: the val loss never goes up.
- **2 epochs:** final val loss 0.169 → **0.136**, accuracy **0.833 → 0.870**. Training longer
  helps a little, but +3.7 points is close to the noise of a 300-review test (±2 points per
  measurement), so do not oversell it. The lower val loss is the more reliable sign.

### Step 5 – After fine-tuning
- Accuracy **0.477 → 0.833**. That is a huge jump from 0.34 % of the parameters.
- My reviews:

| Review | Prediction | Correct? / why |
|---|---|---|
| Bad movie. | negative | ✔ |
| Boring, predictable, and way too long. | negative | ✔ |
| I did not expect to like it, but it was wonderful. | positive | ✔ handles "but" |
| An absolute joy… cast is brilliant. | positive | ✔ |
| Soundtrack great but plot made no sense. | negative | ✔ (mixed, the verdict at the end wins) |
| What a masterpiece. I only fell asleep twice. *(irony)* | negative | ✔ surprisingly, probably "fell asleep" is a strong negative cue |
| It was not boring for a second. *(negation)* | negative | ✘ it reacts to the word "boring" and misses the negation |
| First half dull, ending blew me away. *(opinion change)* | positive | ✔ |
| Una película horrible… *(Spanish)* | negative | ✔ "horrible" is almost the same word in English |
| The bus leaves at eight. *(not a review)* | positive | ✘/meaningless: it is *forced* to choose one of the two labels |

  Interpretation: the model largely uses **keywords** (boring, wonderful, horrible). Negation and
  out-of-scope input reveal that. It is a pattern-matcher trained on 1000 short examples.
- "Capital of France?" is still answered "Paris". **No forgetting was seen**, but this is only
  one question, so it is weak evidence.
  Reasons: the base weights are frozen, the update is small and low-rank, and the training was
  short (1 epoch).

### Step 5b – Lab 1 model vs LoRA model (answers "better or worse than your Lab 1 model?")
The notebook rebuilds the Lab 1 Keras IMDb model (embedding + average pooling + dense, 6 epochs,
IMDb test accuracy 0.861) and gives both models the same 16 reviews: the 7 from Lab 1 + the 9
from step 5 (the bus sentence is not counted).

| Review | Correct | Lab 1 (p pos) | LoRA |
|---|---|---|---|
| Not that bad, actually quite good. | pos | neg (0.00) ✘ | pos ✔ |
| The soundtrack was great but the plot made no sense at all. | neg | pos (0.69) ✘ | neg ✔ |
| It was not boring for a second. | pos | neg (0.00) ✘ | neg ✘ |
| The first half was dull, but the ending blew me away. | pos | neg (0.00) ✘ | pos ✔ |
| the other 12 (clear reviews, irony, Spanish, Lab 1's "first half great, but ... ruined") | | all ✔ | all ✔ |
| **Total** | | **12/16** | **15/16** |

- **The LoRA model is better on my reviews.** Lab 1 averages word embeddings, so it ignores word
  order. It reacts to single words ("bad", "great", "dull") and loses contrast ("…, but …") and
  negation. The LoRA model starts from a pre-trained language model that reads the words in order,
  so it gets the "but" reviews right.
- Both fail the negation "not boring", and both call the bus sentence positive (forced choice).
- Lab 1 is extremely over-confident: p = 0.00 / 1.00 even when wrong.
- Don't compare the test accuracies directly (0.861 vs 0.833): different datasets (25,000 long
  IMDb reviews vs 1,000 short SST-2 sentences). 16 reviews is also a small test.

### Step 6 – Save / reload
- Adapter on disk **1.87 MB** vs ~270 MB base model.
- Files: `adapter_config.json` (r, alpha, target modules, base model name),
  `adapter_model.safetensors` (only A and B matrices), and an auto-generated `README.md`.
- Reloaded accuracy is **0.833**, identical to before, so the adapter alone fully restores the
  behaviour. Practical value: one base model + many tiny task adapters you can swap.

### Step 7a – Rank experiment (1 epoch, alpha = 2r)
| r | trainable params | time (s) | accuracy |
|---|---|---|---|
| 1 | 57,600 | 13 | 0.743 |
| 2 | 115,200 | 13 | 0.797 |
| 8 | 460,800 | 13 | 0.837 |
| 16 | 921,600 | 13 | 0.850 |
| 64 | 3,686,400 | 13 | 0.870 |
| 256 | 14,745,600 | 14 | 0.877 |

- **Diminishing returns:** going from 1 to 8 gives +9 points. Going 8× larger again (8 → 64)
  gives only +3 points, and 256 adds less than 1 more point. Most of the gain comes from a very small rank.
  This supports the LoRA assumption that the task needs only a low-rank change.
- **Training time does not change** (13 s). The cost is dominated by the forward/backward pass
  through the frozen 135 M model, not by the tiny adapter.
- Note on noise: with 300 test reviews, one standard error is about ±2 percentage points.
  So 0.850 vs 0.870 vs 0.877 are **not clearly different**. Only the low-rank end is clear.
- Also visible in the plots: r = 1 and r = 2 start from a higher loss and converge more slowly.

### Step 7b – I ran all three experiments plus extreme values
**Learning rate (r = 8):**
| lr | accuracy | loss curve |
|---|---|---|
| 5e-5 | 0.483 | loss goes down very slowly (1.7 → 0.53). Steps are too small, so it has barely learned → like the base model |
| 5e-4 (default) | 0.837 | fast and stable |
| 5e-3 | 0.867 | even faster, and the lowest val loss of all (≈0.10). It worked here, but is closer to instability |
| 5e-2 (extreme) | 0.517 | **unstable**: train loss starts at about 9, val loss falls to 0.41 and then jumps to 3.7. The steps are too large, and the model ends up close to one label |

**Number of training reviews (batch 16, 1 epoch):**
| reviews | optimizer steps | accuracy |
|---|---|---|
| 50 | 3 | 0.477 (no change from base) |
| 100 | 6 | 0.483 |
| 250 | 16 | 0.673 |
| 1000 | 63 | 0.840 |

Important: with 1 epoch, fewer reviews also means **fewer optimizer steps**. 50 reviews = only 3
updates. So part of the effect is "not enough training", not only "not enough data". The smallest
number that clearly "works" with these settings is about 250.

**Target layers (r = 8):**
| layers | params | accuracy |
|---|---|---|
| q | 276,480 | 0.810 |
| q + v | 460,800 | 0.837 |
| q + k + v + o | 921,600 | 0.853 |

More adapted matrices help a bit, similar to a higher rank (more trainable capacity).

**Which setting matters most?** The **learning rate** and the **amount of training
(data/steps)** decide whether it works *at all* (0.48 vs 0.84). Rank and target layers only
fine-tune the result between about 0.74 and 0.88. The rank matters only when it is extremely small.

### Step 8 – Teaching invented facts (NORDVIK-9, 22 Q/A pairs, r = 16, q/k/v/o, lr 1e-3)
- **Before training:** the model confidently **hallucinates**: "a Soviet-era ballistic missile
  system", "designed by the German Aerospace Center", "10-tonne robot for deep space", "battery
  lasts 12 hours". It never says "I don't know".
- **5 epochs:** half-learned and mixed up: "a polar ice-shelf", "an autonomous ice-shelter",
  built by "Elin **Petrov**" (right first name, invented surname), weight "10 kg" (wrong), nickname
  "a 'snow-clearing tower'", price "$1,000". The training loss is still 1.2. It recombines words of
  the training answers wrongly. These half-trained answers change from run to run (an earlier run
  gave "Elin" without a surname and "snowboard"), because GPU training is not bit-exact. The
  30- and 100-epoch answers are the same in every run.
- **30 epochs:** training questions are answered **word for word**. New phrasings:
  - "Tell me who designed NORDVIK-9" → Elin Brask ✔ ("designed" ≈ "built"; I also had "inventor")
  - "How heavy is the NORDVIK-9 robot?" → 340 kg ✔
  - "What do people call NORDVIK-9?" → 'Snöbollen' ✔
  - "For how many hours does the battery last?" → **8 hours ✘** (true: 6 hours). It mixed up
    facts: **8** is the top speed (8 km/h). The model learned associations, not a clean database.
  - "How much does it cost?" (never given) → "$500" ✘ **made up**. Fine-tuning does not teach
    the model to say "I don't know". It answers in the learned style.
- **100 epochs:** the same as 30. The loss was already about 0 (memorised). Nothing more to learn.
- **Unrelated question** (capital of France) → still "Paris" at 5, 30 and 100 epochs, so no
  forgetting was seen with this small adapter.
- **Two phrasings per fact:** I wrote most facts twice. The paraphrased questions mostly worked,
  but I did **not** run a comparison with one phrasing per fact, so I cannot claim the second
  phrasing caused it. It is a reasonable hypothesis (more varied data → better generalisation),
  not a measured result.
- **Interpretation:** LoRA on 22 examples is *memorisation* with some generalisation to close
  paraphrases. For reliable factual knowledge, **retrieval (RAG)** is usually better than
  fine-tuning.

---

## 4. Part B – Lamp assistant (lab2b_lamp_training)

### What happens
- The same prompt as `llm_main.py`: instructions + a JSON format + the current LED state + the user
  command. An answer only counts if it is **valid JSON with 3 booleans + a message** *and* all
  three LEDs are right.
- Training data (2,000 examples) is **generated automatically** by `random_example`. There are six
  kinds of commands: one LED, two LEDs, all on/off, toggle (single or all), "only X", and unclear
  (not a lamp command → keep the state). The correct target JSON is computed by code. The test
  commands are excluded from training.
- Adapter: r = 16, alpha = 32, q/k/v/o, 3 epochs, lr 5e-4, batch 8. It was already trained and
  is loaded from `lamp_adapter.zip`.

### Without training (8 / 35)
- The base model mostly **copies the template from the prompt**: often `led1/2/3 = true` and
  `"message": "short message to the user"`. It copies the example literally instead of filling it in.
  Sometimes it echoes the command as the message.
- It **ignores the current LED state** (it answers ●●● whatever the state was).
- "tell me a joke" → it tells a strange story, which is **not JSON at all**. "swap the state of led1" →
  JSON without a "message" key → invalid.
- The 8 "correct" answers are mostly **luck**: commands whose correct answer happened to be ●●●,
  or where the state did not change.

### With training (35 / 35)
- Every answer is valid JSON, and the state is used correctly. That includes toggles ("invert the leds"
  with ○●● → ●○○) and hand-written phrasings never seen in training: "kill the second light",
  "shut everything down", "it is too bright, turn off two and three", "dim the lights" (unchanged).
- The messages ("LED1 and LED3 are on.", "Sorry, I can only turn the three LEDs on and off.") come
  **exactly from `message_for()`** in the data generator. The model reproduces the style of its
  training targets.
- "trainable params: 0" is printed because `PeftModel.from_pretrained` loads the adapter in
  inference mode (frozen). It is not a bug.

### My own commands (sequence starting from ○○○)
| Command | Trained model | Correct? |
|---|---|---|
| turn on led 1 | ●○○ | ✔ |
| now the third one as well | ●○● | ✔ |
| toggle led 2 | ●●● | ✔ |
| only the middle lamp | ○●○ | ✔ |
| what is the weather like? | ○●○ "Sorry…" | ✔ unchanged |
| everything off | ○○○ | ✔ |
| **trun on teh secnd led** (typos) | ○○● | ✘ should be ○●○, so typos break it |
| long polite "…switch on the first lamp, thank you very much" | ●○● | ✔ |
| turn on led 4 | ●○● (unchanged) | LEDs ✔, but the message is not "Sorry…" |
| turn on led 2 and led 3 but not led 1 | ○●● | ✔ |
| make it darker | ○●● "Sorry…" | ✔ (treated as unclear) |
| lights on | ●●● | ✔ |

The base model answered ●●● "short message to the user" to everything.

**What training examples would fix the mistakes?** Add commands with spelling mistakes
(data augmentation: random character swaps), more non-existent LED numbers (led 0, led 4, led 9)
with the "Sorry" target, and relative commands ("brighter", "darker", "one more").

### Step 7 – Lamp board (live)
`lamp_board.py` is a Tkinter GUI + TCP server on 127.0.0.1:8765. The notebook sends
`{"type": "set", led1..3}` and reads the state back. This cell needs **typing** (`input()`), so
it is done live in the lab session. On this computer, Tkinter must first be installed:
`sudo apt install python3-tk`.
Things to show: click some lamps by hand, then type "toggle led 1". The model gets the *current*
board state in the prompt, so the toggle works with the actual state.

### Interpretation (why it matters)
- Prompting alone could not make a 135 M model follow a strict output format. Fine-tuning on
  **2,000 synthetic examples** made it 100 % on the test, with a 3.6 MB adapter.
- **Synthetic data generation** is powerful: no human labelling, and the correct answers are
  computed by code. But the model only covers what the generator covers (typos, "led 4").
- A small specialised fine-tuned model can beat a large general model at a narrow task.
  It is cheap, fast, and runs locally.

---

## 5. Likely teacher questions – short answers

- **Why freeze the base model?** Fewer parameters to train (less memory: no gradients/optimizer
  state for 134 M weights), less forgetting, and tiny adapters that are easy to store and swap.
- **What does r control?** The capacity of the update (rank of B·A). Higher r → more parameters,
  slightly better results, quickly diminishing returns.
- **Why is B initialised to zero?** So that BA = 0 at the start. Training begins exactly from the
  pre-trained model.
- **How do you detect overfitting in the plot?** The val loss rises while the train loss falls.
  We did not see it in the sentiment task. In step 8 the "val" set *is* the training set, so it cannot show overfitting.
- **Why is accuracy measured with logits instead of generated text?** It is deterministic and
  always gives one of the two labels. Free text could be "This review is negative." or anything else.
- **Did the model forget general knowledge?** In our tests no ("Paris" kept). LoRA + short
  training limits forgetting, but it can still happen with long/aggressive training.
- **Fine-tuning vs prompting vs RAG:** prompting = no training, but a small model ignores it.
  Fine-tuning = teaches format/behaviour well, facts only partly (made-up costs, mixed-up
  numbers). RAG = best for facts that change or must be exact.

---

## 6. Files

| File | What it is |
|---|---|
| `lab2_lora.ipynb` | Part A, executed with all tasks filled in (my questions, reviews, all experiments, Step 5b Lab 1 comparison, NORDVIK-9 facts). An **"Answers, step N"** cell after every step answers its "things to try" |
| `lab2b_lamp_training.ipynb` | Part B, executed up to step 6, with an "Answers" cell after every step. Step 7 (lamp board chat) is done live: it needs Tkinter (`sudo apt install python3-tk`), which is not available in the venv's Python 3.14 |
| `report_lab2.pdf` | **Upload this**: 2-page condensed report (key console output, training log, plots, Step 5b comparison, conclusions) |
| `make_report.py` | rebuilds `report_lab2.pdf` from the saved notebook outputs (`python make_report.py`) |
| `sentiment_adapter/` | saved sentiment LoRA adapter (step 6) |
| `lamp_adapter/` | unzipped lamp adapter |
| `lora_runs/` | Trainer output folder (empty, `save_strategy="no"`) |
