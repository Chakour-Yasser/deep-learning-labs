# Lab 01 — Multi-Layer Perceptron on the Dry Bean Dataset

Notebook: [`mlp_dry_bean.ipynb`](mlp_dry_bean.ipynb)
Statement by Geoffroy Peeters — 2026-02-18

A first end-to-end PyTorch pipeline: load tabular data with pandas, wrap it in a `Dataset`, write
an MLP with `nn.Module`, and write the training loop by hand rather than calling a `.fit()`.

This lab is graded by peer review and ships with **deliberate mistakes to find** — two in the text,
plus real bugs in the provided code.

## The task

Classify 13 611 dry beans into 7 varieties (Barbunya, Bombay, Cali, Dermason, Horoz, Seker, Sira)
from 16 geometric features (area, perimeter, axis lengths, eccentricity, solidity…).

Architecture: `16 -> 128 -> 64 -> 64 -> 7`, ReLU between layers, Adam at `lr = 0.001`, batch size
64, 80/20 train/validation split, standardized features.

## Errors found in the statement

1. **"we use a `softmax` activation at the end"** — there must be **no** softmax in the model.
   `nn.CrossEntropyLoss` already applies `log_softmax` internally; adding one applies it twice,
   which compresses the logits and shrinks the gradients. The model outputs raw logits.
2. **"We use a loss named `MSE` since we deal multi-class classification"** — MSE is a regression
   loss. The correct one, and the one the provided code actually uses, is the cross-entropy.
3. A third one in the main-loop description: *"we set the model in train mode using
   `model.eval()`"* — `model.eval()` sets **evaluation** mode.

## Bugs found in the provided code

| # | Bug | Consequence |
|---|---|---|
| 1 | `valid_loader = DataLoader(train_dataset, ...)` | The "validation" metrics were computed **on the training data** — the validation curve was meaningless |
| 2 | `patience`, `best_loss`, `counter` initialized **inside** the epoch loop | `best_loss` was reset to `inf` every epoch, so the comparison always succeeded, `counter` never grew and early stopping could never trigger |
| 3 | `!rm` / `!unzip` shell commands | Fail on Windows — the saved outputs were a series of *"n'est pas reconnu en tant que commande interne"*. Replaced by `zipfile` / `shutil` |
| 4 | `train_correct.double()` | `float64` is unsupported on the Apple-Silicon (`mps`) backend; plain Python floats work everywhere |

## Results

Re-run end to end on this machine (Apple Silicon, `mps` backend):

```
Epoch   5: train loss 0.2039 | valid loss 0.1865 | train acc 0.9256 | valid acc 0.9313
Epoch  20: train loss 0.1847 | valid loss 0.1744 | train acc 0.9286 | valid acc 0.9324
Epoch  30: train loss 0.1731 | valid loss 0.1733 | train acc 0.9348 | valid acc 0.9339

Early stopping at epoch 32: the validation loss has not improved for 10 epochs.
Best epoch: 22 | validation loss 0.1658 | validation accuracy 0.9376
```

Per-class results of the restored best model:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| BARBUNYA | 0.965 | 0.925 | 0.944 | 265 |
| BOMBAY | 1.000 | 1.000 | 1.000 | 104 |
| CALI | 0.943 | 0.957 | 0.950 | 326 |
| DERMASON | 0.935 | 0.941 | 0.938 | 709 |
| HOROZ | 0.966 | 0.956 | 0.961 | 386 |
| SEKER | 0.941 | 0.951 | 0.946 | 406 |
| SIRA | 0.888 | 0.892 | 0.890 | 527 |
| **overall accuracy** | | | **0.938** | 2723 |

> **Note on the numbers.** The original notebook reported ~96% "validation" accuracy. That figure
> was inflated by bug 1: it was training accuracy in disguise. The honest validation accuracy is
> **93.8%**. Fixing a bug is allowed to make the reported score go *down*.

Bombay is perfectly separated — it is by far the largest bean, so its area alone identifies it.
Almost all the remaining error is the **Sira ↔ Dermason** pair (F1 of 0.89 against ≥0.94
everywhere else): the two varieties overlap in size and shape, and the 16 geometric features simply
do not separate them.

## Takeaways

- The whole loop is explicit: `zero_grad()` → forward → loss → `backward()` → `step()`. There is no
  hidden magic, which is exactly why bug 1 was invisible — the code ran fine and produced a
  plausible curve.
- **Early stopping needs its state outside the loop.** It also pays to keep the *weights* of the
  best epoch, not just to stop: here the best model is at epoch 22 while training stopped at 32.
- `model.train()` / `model.eval()` and `torch.no_grad()` are three different things: the first two
  switch the behaviour of dropout and batch-norm, the third stops autograd from recording.

## Running it

```bash
pip install torch pandas numpy matplotlib scikit-learn openpyxl
```

The first cell downloads the Dry Bean dataset from the UCI repository. `openpyxl` is required to
read the `.xlsx` file. The whole notebook runs in about a minute on CPU. Outputs are committed.
