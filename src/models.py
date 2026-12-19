"""Forecasting models. Every function returns predictions with two columns: 30 and 60 min."""
import numpy as np
import torch
from torch import nn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge

H = [2, 4]        # 30 and 60 minutes in 15-minute steps


# ---------- Statistical baselines ----------
def persistence(X):
    """Glucose stays the same as now."""
    return np.repeat(X[:, -1:], 2, axis=1)


def linear_trend(X):
    """The change of the last 30 minutes continues."""
    slope = (X[:, -1] - X[:, -3]) / 2
    return np.stack([X[:, -1] + slope * h for h in H], axis=1)


def autoregressive(train, X):
    """AR(12): learn one step ahead and repeat it 2 or 4 times."""
    # Pairs (12 values -> next value) are taken from inside the training windows
    model = LinearRegression().fit(train["X"][:, :-1], train["X"][:, -1])
    hist, out = X[:, 1:].copy(), []
    for step in range(1, max(H) + 1):
        nxt = model.predict(hist)
        hist = np.column_stack([hist[:, 1:], nxt])
        if step in H:
            out.append(nxt)
    return np.stack(out, axis=1)


# ---------- Classical machine learning ----------
def ridge(train, X, alpha):
    mean, std = train["X"].mean(), train["X"].std()
    model = Ridge(alpha=alpha).fit((train["X"] - mean) / std, train["y"])
    return model.predict((X - mean) / std)


def boosting(train, X, leaves):
    out = []
    for k in range(2):
        model = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.06, random_state=0,
                                              max_leaf_nodes=leaves, early_stopping=False)
        out.append(model.fit(train["X"], train["y"][:, k]).predict(X))
    return np.stack(out, axis=1)


# ---------- Deep learning ----------
class LSTM(nn.Module):
    """Reads the 12 values one by one and keeps a memory (hidden state)."""
    def __init__(self, size):
        super().__init__()
        self.lstm = nn.LSTM(1, size, batch_first=True)
        self.out = nn.Linear(size, 2)

    def forward(self, x):
        states, _ = self.lstm(x.unsqueeze(-1))
        return self.out(states[:, -1])


class CausalConv(nn.Module):
    """Convolution that sees only the past: padding is added on the left side."""
    def __init__(self, c_in, c_out, dilation):
        super().__init__()
        self.pad = 2 * dilation
        self.conv = nn.Conv1d(c_in, c_out, kernel_size=3, dilation=dilation)
        self.skip = nn.Conv1d(c_in, c_out, kernel_size=1)

    def forward(self, x):
        return torch.relu(self.conv(nn.functional.pad(x, (self.pad, 0)))) + self.skip(x)


class TCN(nn.Module):
    """Three causal convolutions with growing step: 1, 2, 4. Together they see all 12 values."""
    def __init__(self, size):
        super().__init__()
        self.net = nn.Sequential(CausalConv(1, size, 1), CausalConv(size, size, 2),
                                 CausalConv(size, size, 4))
        self.out = nn.Linear(size, 2)

    def forward(self, x):
        return self.out(self.net(x.unsqueeze(1))[:, :, -1])


def fit_network(Net, size, train, val, seed, max_epochs=60, patience=6):
    """Train with early stopping. Returns a function that makes predictions."""
    torch.manual_seed(seed)
    mean, std = train["X"].mean(), train["X"].std()      # from the training part only
    inp = lambda X: torch.tensor((X - mean) / std, dtype=torch.float32)
    # The network learns the CHANGE from the last value, not the value itself
    tgt = lambda d: torch.tensor((d["y"] - d["X"][:, -1:]) / std, dtype=torch.float32)
    xt, yt, xv, yv = inp(train["X"]), tgt(train), inp(val["X"]), tgt(val)

    model, loss_fn = Net(size), nn.MSELoss()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    best, state, wait = np.inf, None, 0
    for _ in range(max_epochs):
        model.train()
        for idx in torch.randperm(len(xt)).split(256):
            opt.zero_grad()
            loss_fn(model(xt[idx]), yt[idx]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            loss = loss_fn(model(xv), yv).item()
        if loss < best:
            best, wait = loss, 0
            state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait == patience:
                break
    model.load_state_dict(state)
    model.eval()

    def predict(X):
        with torch.no_grad():
            return X[:, -1:] + model(inp(X)).numpy() * std
    return predict
