# Lab 03 — Recurrent Networks for Classification: IMDB Movie Reviews

Notebook: [`rnn_imdb_classification.ipynb`](rnn_imdb_classification.ipynb)
Statement by Geoffroy Peeters, with the help of Stéphane Lathuilière

Many-to-one sequence classification: predict whether a movie review is positive or negative. Two
models are built on the same embedding layer, and the comparison between them is the point of the
lab.

## The setup

- **Data**: 25 000 training + 25 000 test IMDB reviews, already encoded as sequences of dictionary
  indices. Only the 5 000 most frequent words are kept; indices 0/1/2 are `<PAD>`/`<START>`/`<UNK>`.
- **Preprocessing**: reviews have very different lengths, so they are truncated and zero-padded to
  `T_x = 100` tokens. Both are done in **`pre` mode** — at the *beginning* of the sequence. That is
  deliberate for a many-to-one model: the decision is read off the last time step, so the
  informative tokens must sit at the end and the padding at the start.
- **Training**: Adam at `lr = 0.001`, batch size 64, 8 epochs, `BCELoss` on a sigmoid output.

## The two models

**1. Averaged embeddings.** `Embedding(5000, 32)` → mean over time → `Linear(32, 1)` → sigmoid.
No notion of word order whatsoever: this is a bag of words with a learned representation.

**2. LSTM.** `Embedding(5000, 32)` → `LSTM(32, 100)` → take the output at the last time step →
`Linear(100, 1)` → sigmoid.

| Model | Train accuracy | Test accuracy |
|---|---|---|
| Averaged embeddings | ~86.7% | ~84.5% |
| LSTM | ~91.1% | ~84.7% |

**The interesting result is that the LSTM barely wins.** It fits the training set much better
(+4.4 points) but generalizes by 0.2 points — the extra capacity mostly memorizes. Two reasons:
sentiment on IMDB is largely *lexical* (the presence of "boring", "waste", "brilliant" carries most
of the signal, wherever it appears), which the bag-of-words model already captures; and truncating
to the last 100 tokens throws away exactly the long-range dependencies an LSTM is meant to exploit.
The LSTM is also roughly an order of magnitude slower per epoch, since its recurrence cannot be
parallelized over time.

## The embedding learns semantics for free

The model is only ever told "positive" or "negative", never anything about words. Yet the nearest
neighbours of **great** in the trained embedding, in Euclidean distance, are:

```
fun, masterpiece, excellent, friendship, definite
```

Words that play the same *role in a positive review* end up close together, because the only way
for the network to reduce its loss is to map interchangeable words to interchangeable vectors.

## Bugs found in the provided code

| # | Bug | Consequence |
|---|---|---|
| 1 | `train()` looped over the global `param.n_epoch` instead of its `n_epoch` argument | The argument was silently ignored |
| 2 | Loss and accuracy averaged per-batch means (`/len(y)` then `/len(data_loader)`) | Over-weights the last, smaller batch; now weighted by batch size |
| 3 | The nearest-neighbour search ranked `<PAD>`, `<START>` and `<UNK>` alongside real words | Non-words could appear in the answer to question (03) |
| 4 | `model` was reassigned from `SimpleModel` to `LstmModel` | Re-running the embedding question after the LSTM section silently analysed the wrong model. Both are now bound to explicit names |

`train()` also returns a history now, and the loss/accuracy curves are plotted.

## Note on the outputs

The outputs of the **data exploration** cells (length histogram, decoded review, tensor shapes) are
the original ones and still valid. The outputs of the cells that were modified — the training
functions and the two training runs — were cleared: re-running requires downloading the IMDB
dataset through Keras and about 10 minutes of LSTM training, and keeping stale numbers next to
edited code would be misleading. The accuracies quoted above are from the original run.

## Running it

```bash
pip install torch keras numpy matplotlib
```

Keras is used **only** to download and decode the IMDB dataset; the models themselves are pure
PyTorch. The dataset (~17 MB) downloads on first use.
