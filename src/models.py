"""MLP model and training loop (PyTorch), baseline models (scikit-learn)."""
import copy

import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from torch import nn

from config import RF_PARAMS, RF_SEEDS

# (name, seed); Linear Regression is deterministic, so it runs once
BASELINE_RUNS = [("Linear Regression", None)] + [("Random Forest", s) for s in RF_SEEDS]


def make_baseline(name, seed=None):
    """Untrained baseline model."""
    if name == "Linear Regression":
        return LinearRegression()
    return RandomForestRegressor(**{**RF_PARAMS, "random_state": seed})


def build_mlp(n_inputs, hidden, dropout=0.0):
    """Linear -> ReLU (-> Dropout) for each hidden layer, then one linear output."""
    layers, width = [], n_inputs
    for units in hidden:
        layers += [nn.Linear(width, units), nn.ReLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        width = units
    layers.append(nn.Linear(width, 1))
    return nn.Sequential(*layers)


def count_params(model):
    """Number of trainable weights and biases."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_mlp(model, X_train, y_train, X_val, y_val, *, seed, lr, batch_size,
              max_epochs, patience, device):
    """Adam + MSE, early stopping on the validation loss (best weights restored).

    Returns (model, history, best_epoch); history = [(epoch, train_loss, val_loss), ...].
    """
    model.to(device)
    Xtr = torch.as_tensor(X_train, device=device)
    ytr = torch.as_tensor(y_train, device=device).view(-1, 1)
    Xva = torch.as_tensor(X_val, device=device)
    yva = torch.as_tensor(y_val, device=device).view(-1, 1)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    shuffle_gen = torch.Generator(device=device).manual_seed(seed)  # batch order

    best_loss, best_state, best_epoch, waited = float("inf"), None, 0, 0
    history = []
    n = len(Xtr)
    for epoch in range(1, max_epochs + 1):
        model.train()
        order = torch.randperm(n, device=device, generator=shuffle_gen)
        running = torch.zeros((), device=device)
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            optimizer.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            optimizer.step()
            running += loss.detach() * len(idx)
        train_loss = (running / n).item()

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(Xva), yva).item()
        history.append((epoch, train_loss, val_loss))

        if val_loss < best_loss:
            best_loss, best_epoch, waited = val_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            waited += 1
            if waited >= patience:
                break

    model.load_state_dict(best_state)
    return model, history, best_epoch


def predict(model, X, device):
    """Predictions in eval mode (no dropout)."""
    model.eval()
    with torch.no_grad():
        return model(torch.as_tensor(X, device=device)).squeeze(1).cpu().numpy()
