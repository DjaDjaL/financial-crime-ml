"""Project 2A, step 4b: an autoencoder (PyTorch) as an anomaly detector, compared with the supervised models.

The idea in one paragraph
-------------------------
An autoencoder is a neural network trained to COPY its input through a narrow middle layer (the "bottleneck").
The encoder compresses a payment (~150 numbers) into 16 numbers; the decoder rebuilds the 150 numbers from those 16.
Because 16 numbers cannot store everything, the network must learn the regularities of the payments it sees most
(typical combinations of amount, hour, counts, devices...). After training on legitimate payments, a payment that
does not follow those regularities is rebuilt badly: its RECONSTRUCTION ERROR (mean squared difference between input
and output) is high. That error is the anomaly score. No fraud label is needed to build the score, only (here) to
choose which payments to learn from.

Why try it, and what to expect
------------------------------
- Fraud labels arrive late (chargebacks) and new fraud patterns have no labelled examples yet; an anomaly detector can
  flag "strange" payments without having seen fraud. It can also feed a supervised model as an extra feature.
- Its weakness: "unusual" is not "fraudulent". Many frauds look normal (a stolen card used for an ordinary purchase),
  and many legitimate payments are unusual (rare product, new device). On a dataset with 14 000 labelled frauds, a
  supervised model such as LightGBM, which learns directly what fraud looks like, is expected to do much better.
  Autoencoders tend to shine when labels are scarce, noisy or delayed, and when the target behaviour is genuinely rare
  and different from the bulk (e.g. some money-laundering patterns, machine faults, intrusion detection).

Training choices
----------------
- Inputs: the same prepared columns as the logistic regression of step 2 (signed log, median + "was missing"
  indicator, standardisation, one-hot categories), plus the behavioural features of step 3; values clipped to
  [-5, 5] standard deviations so that a few extreme values do not dominate the squared error. The 339 V columns are
  left out (unknown meaning, heavily missing, strongly correlated), as for the logistic regression.
- Learned on LEGITIMATE training payments only ("novelty detection"): the network learns what normal looks like.
  A fully unsupervised variant (all training payments, no label at all) is also reported.
- Architecture: inputs -> 64 -> 16 -> 64 -> inputs, ReLU activations (max(0, x), the standard non-linearity), loss =
  mean squared error, optimiser Adam (gradient descent with an adaptive step per weight), learning rate 0.001,
  mini-batches of 1 024 payments, at most 20 passes over the data (epochs), early stopping when the error on a
  held-out 10 % of the legitimate training payments stops improving for 3 epochs (the validation block is not used to
  train or stop: it stays an honest evaluation set).
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer

from fincrime.fraud.baselines import make_logistic

CLIP = 5.0


def make_preprocessor(extra_heavy: list[str], extra_plain: list[str]) -> ColumnTransformer:
    """The step-2 preparation (unfitted), with extra columns; reused so the autoencoder sees the same inputs."""
    return make_logistic(extra_heavy=extra_heavy, extra_plain=extra_plain).named_steps["prep"]


def to_matrix(prep: ColumnTransformer, df: pd.DataFrame) -> np.ndarray:
    """Apply a FITTED preparation; dense float32 matrix clipped to [-CLIP, CLIP]."""
    x = prep.transform(df)
    if hasattr(x, "toarray"):  # one-hot encoding can return a sparse matrix
        x = x.toarray()
    return np.clip(np.asarray(x, dtype=np.float32), -CLIP, CLIP)


def build_autoencoder(n_inputs: int, hidden: int = 64, bottleneck: int = 16):
    from torch import nn

    return nn.Sequential(
        nn.Linear(n_inputs, hidden), nn.ReLU(),       # encoder
        nn.Linear(hidden, bottleneck), nn.ReLU(),     # bottleneck: 16 numbers per payment
        nn.Linear(bottleneck, hidden), nn.ReLU(),     # decoder
        nn.Linear(hidden, n_inputs),                  # back to the input size (no activation: values can be < 0)
    )


def reconstruction_error(model, x: np.ndarray, batch: int = 8192, per_feature: bool = False) -> np.ndarray:
    """Mean squared reconstruction error per row (or per row and input column if per_feature)."""
    import torch

    model.eval()
    out = []
    with torch.no_grad():  # no gradient needed to score
        for i in range(0, len(x), batch):
            xb = torch.from_numpy(x[i : i + batch])
            err = (model(xb) - xb) ** 2
            out.append((err if per_feature else err.mean(dim=1)).numpy())
    return np.concatenate(out)


def train_autoencoder(
    x: np.ndarray,
    hidden: int = 64,
    bottleneck: int = 16,
    epochs: int = 20,
    batch: int = 1024,
    lr: float = 1e-3,
    patience: int = 3,
    holdout: float = 0.1,
    seed: int = 0,
):
    """Train on the rows of x; early stopping on a random held-out share of x. Returns (model, history)."""
    import torch
    from torch import nn

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(x))
    n_hold = int(holdout * len(x))
    x_fit, x_hold = x[idx[n_hold:]], x[idx[:n_hold]]

    model = build_autoencoder(x.shape[1], hidden, bottleneck)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    x_fit_t = torch.from_numpy(x_fit)
    best_loss, best_state, bad_epochs, history = np.inf, None, 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.from_numpy(rng.permutation(len(x_fit_t)))
        total = 0.0
        for i in range(0, len(order), batch):
            xb = x_fit_t[order[i : i + batch]]
            optimiser.zero_grad()            # reset gradients from the previous mini-batch
            loss = loss_fn(model(xb), xb)    # how badly the batch is rebuilt
            loss.backward()                  # back-propagation: gradient of the loss for every weight
            optimiser.step()                 # move every weight a small step against its gradient
            total += loss.item() * len(xb)
        hold_loss = float(reconstruction_error(model, x_hold).mean())
        history.append({"epoch": epoch, "train_loss": total / len(x_fit_t), "holdout_loss": hold_loss})
        if hold_loss < best_loss - 1e-5:
            best_loss, best_state, bad_epochs = hold_loss, copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    model.load_state_dict(best_state)  # keep the weights of the best epoch, not the last one
    return model, pd.DataFrame(history)
