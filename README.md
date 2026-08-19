# Deep Learning Labs — Télécom Paris

Practical work (*travaux pratiques*) from the deep learning courses at Télécom Paris, in PyTorch.
The four labs walk through the standard architecture families: a fully-connected network on tabular
data, a convolutional network on images, and recurrent networks used first to classify a sequence
and then to generate one.

## Contents

| Lab | Architecture | Data | Highlights |
|---|---|---|---|
| [01 — MLP](01-mlp-dry-bean/) | Multi-layer perceptron | Dry Bean (13 611 samples, 16 features, 7 classes) | `nn.Module`, `Dataset`/`DataLoader`, training loop written by hand, early stopping |
| [02 — CNN](02-cnn-lenet-mnist-cifar/) | LeNet-5, ResNet18 | MNIST, CIFAR10 | Convolutions and pooling, Sequential API, confusion matrix, data augmentation, dropout, transfer to a deeper network |
| [03 — RNN classification](03-rnn-imdb-classification/) | Embedding + mean, Embedding + LSTM | IMDB movie reviews | Many-to-one, padding/truncation, learned embeddings and their neighbourhoods |
| [04 — RNN generation](04-rnn-bach-generation/) | 3-layer stacked LSTM | 36 Bach cello suites (MIDI) | One-to-many language model, autoregressive sampling, temperature |

## Running the notebooks

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Lab 01 runs in about a minute on CPU and is committed with its outputs. Labs 02 to 04 need GPU time
(or a lot of patience): each lab's README says exactly what was re-run and what was verified
another way.

## Repository layout

```
01-mlp-dry-bean/                mlp_dry_bean.ipynb            + README
02-cnn-lenet-mnist-cifar/       cnn_lenet.ipynb               + README
03-rnn-imdb-classification/     rnn_imdb_classification.ipynb + README
04-rnn-bach-generation/         rnn_bach_generation.ipynb     + README
```

The first commit of this repository contains the notebooks exactly as they were submitted; the
following commit fixes the bugs and unfinished cells found while reviewing them. `git log -p` shows
what changed, and each fix is flagged with a `# FIX` comment in the code.

## Credits

Lab statements by the teaching staff of Télécom Paris (Geoffroy Peeters, with the help of Stéphane
Lathuilière). Solutions and write-ups are mine.

See also the companion repository of classical machine learning labs:
[machine-learning-labs](https://github.com/Chakour-Yasser/machine-learning-labs).
