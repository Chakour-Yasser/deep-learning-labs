# Lab 02 — Convolutional Neural Networks: LeNet-5 and ResNet18

Notebook: [`cnn_lenet.ipynb`](cnn_lenet.ipynb)

Train a CNN from scratch, starting from the 1998 LeNet-5 on MNIST and pushing it until it breaks —
then fix it with regularization and, finally, with a modern architecture.

## What is inside

The lab is built as ten tasks. Every one of them runs through the **same `main()` function**, driven
by flags, as the statement requires ("introduce flags to the `main()` function … it should always be
possible to run the original implementation").

| Task | Flag | What it does |
|---|---|---|
| 1–4 | *(defaults)* | LeNet-5 on MNIST, SGD with momentum and weight decay |
| 5 | `show_confusion_matrix` | Which digits get confused, and why |
| 6 | `architecture='lenet_sequential'` | Same network via `nn.Sequential` |
| 7 | `early_stopping_patience`, `restore_best` | Stop after K epochs without improvement, keep the best weights |
| 8 | `dataset='cifar10'`, `architecture='lenet_cifar'` | The same network on colour images |
| 9 | `augment`, `use_dropout` | Random crop + flip, and dropout |
| 10 | `architecture='resnet18'` | An 11.2M-parameter residual network |

**LeNet-5 as implemented** (MNIST is 28×28, not the 32×32 of the paper, so the flatten size is
`16·4·4` rather than `16·5·5`):

```
(1,28,28) -conv5-> (6,24,24) -pool2-> (6,12,12) -conv5-> (16,8,8) -pool2-> (16,4,4)
          -> 256 -> 120 -> 84 -> 10        (44 426 parameters)
```

## Bugs found in the provided code

| # | Bug | Consequence |
|---|---|---|
| 1 | `plot_confusion_matrix` and `LeNetSequential` were **defined below** the `main` that calls them | The notebook only ran because cells had been executed out of order; a fresh "Restart & Run All" raised `NameError` |
| 2 | `cumulative_loss += loss.item()` then `/ samples` | `CrossEntropyLoss` already returns a **mean**, so the loss was divided by the batch size twice. The saved outputs showed a validation loss of `0.00079`, which is not a cross-entropy value |
| 3 | Tasks 6, 8 and 9 defined `LeNetSequential`, `LeNetCIFAR` and a CIFAR loader that were **never run** | The tasks were not actually answered |
| 4 | A single transform shared by train, validation and test | Task 9's augmentation would have been applied to the evaluation splits too, making the metrics noisy. Augmentation is now restricted to the training split |
| 5 | `main2` duplicated the whole training loop for ResNet18 | Against the explicit "avoid duplicate code" instruction; it is now a call to `main` |

Two improvements beyond the fixes: the **ResNet18 stem is adapted for CIFAR** (its ImageNet stem, a
7×7 stride-2 convolution plus stride-2 max-pool, reduces a 32×32 image to 8×8 before the first
residual block), and `main` records a history so the loss/accuracy curves can be plotted — the
"optional" task in the statement.

## Answer to task 5 — which digits are confused?

The confusions follow **shape**, not semantics, because a CNN classifies on local strokes and
curvature. The pairs that dominate the off-diagonal are those that share most of their strokes:

- **4 ↔ 9** — a 9 is a 4 with the top loop closed;
- **3 ↔ 5** and **3 ↔ 8** — the same two right-hand bumps, only the left side differs;
- **7 ↔ 1** — a 7 without its middle bar is nearly a slanted 1;
- **2 ↔ 7** — a 2 with a flat loop keeps only the top bar and the diagonal.

Pairs like 0 and 6 are almost never confused: a closed loop with no ascender is a distinctive shape.
The network's mistakes mirror the ones a human makes on sloppy handwriting.

## Reference results

From the original run, before the fixes (the loss column is the buggy scale, kept here only for the
record — accuracies are unaffected by bug 2):

| Setup | Epochs | Validation accuracy |
|---|---|---|
| LeNet, MNIST | 5 | 97.6% |
| ResNet18, CIFAR10, Adam | 5 | 69.5% |

The expected picture once run to convergence: LeNet reaches ~99% on MNIST but plateaus around 60%
on CIFAR10 — 32×32 colour photographs of objects at arbitrary viewpoints are a different problem
from centred white strokes on black. Augmentation and dropout reduce the train/validation gap;
ResNet18 clears the ceiling outright.

## Note on the outputs

**The outputs of this notebook are stripped.** A full run trains LeNet on MNIST, four LeNet/CIFAR10
variants and a ResNet18 — hours on CPU. What *was* verified programmatically after the fixes:

- every definition cell runs top to bottom in a fresh kernel (no `NameError` from cell ordering);
- the four architectures return `(batch, 10)` logits on their respective input shapes;
- `LeNet` and `LeNetSequential` have exactly the same parameter count, **44 426** — they really are
  the same network;
- `get_data` returns tensors normalized to [-1, 1] and splits of 30 001 / 29 999 / 10 000;
- after one epoch on a 2 000-image subset the loss is **≈ 2.30 = ln(10)**, the correct value for an
  untrained 10-class classifier. That is the direct check on bug 2.

## Running it

```bash
pip install torch torchvision numpy matplotlib scikit-learn seaborn
```

MNIST (~11 MB) and CIFAR10 (~170 MB) download automatically on first use. Use a GPU if you have
one: `main(device='cuda')`, or `device='mps'` on Apple Silicon.
