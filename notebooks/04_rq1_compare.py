"""RQ1: how much do LSTM and TCN improve over simple baselines?

Run from the project folder, once for each diabetes type:
  py notebooks/04_rq1_compare.py t1d
  py notebooks/04_rq1_compare.py t2d
  py notebooks/04_rq1_compare.py t2d nolow    (T2D without recordings where the sensor reads low)
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data import load_dataset
import models as M

name = sys.argv[1] if len(sys.argv) > 1 else "t1d"
if name not in ("t1d", "t2d"):
    raise SystemExit("Use: t1d or t2d")
nolow = "nolow" in sys.argv[2:]
TITLE = {"t1d": "T1D-UOM, type 1 diabetes", "t2d": "ShanghaiT2DM, type 2 diabetes"}[name]
tag = name + ("_nolow" if nolow else "")
DOCS = ROOT / "docs"
DOCS.mkdir(exist_ok=True)
SEEDS = [0, 1, 2]          # networks are trained 3 times, results are averaged
MIN_TEST = 20              # a person needs at least 20 test windows

# ---------- 1. Data ----------
d = load_dataset(name, skip_low_sensor=nolow)
train, val, test = d["train"], d["val"], d["test"]
ids, n = np.unique(test["who"], return_counts=True)
people = ids[n >= MIN_TEST]
print(f"{TITLE}{' (without low-reading sensors)' if nolow else ''}\nWindows: train {len(train['X'])}, "
      f"val {len(val['X'])}, test {len(test['X'])}; people in the test: {len(people)}")


# ---------- 2. Choose settings on the VALIDATION part (the test part is not used here) ----------
def val_rmse(pred):
    return np.sqrt(((val["y"] - pred) ** 2).mean(axis=0)).mean()


def choose(label, options, make):
    scores = {o: val_rmse(make(o)) for o in options}
    best = min(scores, key=scores.get)
    print(f"  {label}: " + ", ".join(f"{o} -> {s:.2f}" for o, s in scores.items()) + f" | best {best}",
          flush=True)
    return best


print("\nValidation RMSE for different settings")
alpha = choose("Ridge alpha", [0.1, 1, 10, 100], lambda a: M.ridge(train, val["X"], a))
leaves = choose("Boosting leaves", [15, 31, 63], lambda q: M.boosting(train, val["X"], q))
lstm = choose("LSTM size", [32, 64, 128], lambda s: M.fit_network(M.LSTM, s, train, val, 0)(val["X"]))
tcn = choose("TCN channels", [16, 32, 64], lambda s: M.fit_network(M.TCN, s, train, val, 0)(val["X"]))

# ---------- 3. Final predictions for the TEST part ----------
X = test["X"]
preds = {
    "Persistence": [M.persistence(X)],
    "Linear trend": [M.linear_trend(X)],
    "AR(12)": [M.autoregressive(train, X)],
    "Ridge": [M.ridge(train, X, alpha)],
    "Gradient boosting": [M.boosting(train, X, leaves)],
    "LSTM": [M.fit_network(M.LSTM, lstm, train, val, s)(X) for s in SEEDS],
    "TCN": [M.fit_network(M.TCN, tcn, train, val, s)(X) for s in SEEDS],
}
NETS = ["LSTM", "TCN"]
BASE = [m for m in preds if m not in NETS]

# ---------- 4. Errors: first for every person, then the average over people ----------
metric = {
    "RMSE": lambda y, p: np.sqrt(((y - p) ** 2).mean(axis=0)),
    "MAE": lambda y, p: np.abs(y - p).mean(axis=0),
    "MARD": lambda y, p: (np.abs(y - p) / y).mean(axis=0) * 100,
}
err = {}      # err[metric][model] = array people x 2 horizons
for k, f in metric.items():
    err[k] = {m: np.mean([[f(test["y"][test["who"] == i], p[test["who"] == i]) for i in people]
                          for p in runs], axis=0) for m, runs in preds.items()}

rows = []
for m in preds:
    row = {"model": m}
    for j, h in enumerate((30, 60)):
        r = err["RMSE"][m][:, j]
        row[f"RMSE_{h}"], row[f"SD_{h}"] = r.mean(), r.std(ddof=1)
        row[f"MAE_{h}"], row[f"MARD_{h}"] = err["MAE"][m][:, j].mean(), err["MARD"][m][:, j].mean()
        base = err["RMSE"]["Persistence"][:, j].mean()
        row[f"gain_{h}_%"] = (base - r.mean()) / base * 100     # gain over persistence
    rows.append(row)
table = pd.DataFrame(rows).round(2)
table.to_csv(DOCS / f"rq1_{tag}_results.csv", index=False)
print("\nTest results: mean over people (SD = difference between people)")
print(table.to_string(index=False))
pd.DataFrame({f"{m}_{h}": err["RMSE"][m][:, j] for m in preds for j, h in enumerate((30, 60))},
             index=pd.Index(people, name="person")).round(2).to_csv(DOCS / f"rq1_{tag}_per_person.csv")

# ---------- 5. Is the difference real? Paired tests over people ----------
rng = np.random.default_rng(0)
tests = []
for net in NETS:
    for b in BASE:
        for j, h in enumerate((30, 60)):
            diff = err["RMSE"][net][:, j] - err["RMSE"][b][:, j]
            boot = rng.choice(diff, (5000, len(diff))).mean(axis=1)
            tests.append({"network": net, "baseline": b, "minutes": h, "diff": diff.mean(),
                          "CI_low": np.quantile(boot, 0.025), "CI_high": np.quantile(boot, 0.975),
                          "better_for": f"{(diff < 0).sum()} of {len(diff)}",
                          "p": wilcoxon(diff).pvalue})
tests = pd.DataFrame(tests)
# Holm correction: many tests are made, so p-values must be stricter
order = tests["p"].to_numpy().argsort()
adj = np.maximum.accumulate(tests["p"].to_numpy()[order] * np.arange(len(tests), 0, -1))
tests.loc[order, "p_holm"] = np.minimum(adj, 1)
tests[["diff", "CI_low", "CI_high"]] = tests[["diff", "CI_low", "CI_high"]].round(2)
tests[["p", "p_holm"]] = tests[["p", "p_holm"]].round(4)
tests.to_csv(DOCS / f"rq1_{tag}_tests.csv", index=False)
print("\nDifference in RMSE (minus = network is better), 95% interval, Wilcoxon test")
print(tests.to_string(index=False))

# ---------- 6. Where are the errors? Low, normal and high glucose ----------
zones = {"below 70": (0, 70), "70-180": (70, 180.01), "above 180": (180.01, 1000)}
rows = []
for m, runs in preds.items():
    row = {"model": m}
    for j, h in enumerate((30, 60)):
        y = test["y"][:, j]
        for z, (a, b) in zones.items():
            k = (y >= a) & (y < b)
            row[f"{h}: {z}"] = np.mean([np.sqrt(((y[k] - p[k, j]) ** 2).mean()) for p in runs]) if k.any() else np.nan
    rows.append(row)
by_zone = pd.DataFrame(rows).round(1)
by_zone.to_csv(DOCS / f"rq1_{tag}_by_zone.csv", index=False)
print("\nRMSE by true glucose (all test windows together)")
print(by_zone.to_string(index=False))

# ---------- 7. Figures ----------
INK, MUTED, GRID, GREY, BLUE, ORANGE = "#0b0b0b", "#52514e", "#e1e0d9", "#898781", "#2a78d6", "#eb6834"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False})
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
jitter = rng.uniform(-0.16, 0.16, len(people))
for j, (ax, h) in enumerate(zip(axes, (30, 60))):
    for i, m in enumerate(preds):
        r, color = err["RMSE"][m][:, j], BLUE if m in NETS else GREY
        ax.scatter(r, i + jitter, s=14, color=color, alpha=0.3, linewidths=0)
        ax.scatter(r.mean(), i, s=90, color=color, edgecolors="white", linewidths=2, zorder=3)
        ax.annotate(f"{r.mean():.1f}", (r.mean(), i), xytext=(0, 9), textcoords="offset points",
                    ha="center", color=INK, fontsize=9, zorder=4,
                    bbox={"fc": "white", "ec": "none", "alpha": 0.8, "pad": 0.5})
    ax.set_title(f"{h} minutes ahead", loc="left", color=INK)
    ax.set_xlabel("RMSE, mg/dL (lower is better)")
    ax.set_xlim(left=0)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
axes[0].set_yticks(range(len(preds)), list(preds))
axes[0].invert_yaxis()
fig.suptitle(f"{TITLE}: large dot = mean, small dots = {len(people)} people, blue = neural networks",
             x=0.01, ha="left", color=INK, fontsize=11)
fig.tight_layout()
fig.savefig(DOCS / f"rq1_{tag}_models.png", dpi=150)

# Example: the person with the middle error, the day with most forecasts
mid = people[np.argsort(err["RMSE"]["LSTM"][:, 0])[len(people) // 2]]
k = np.flatnonzero(test["who"] == mid)
days = pd.to_datetime(test["time"][k]).normalize()
k = k[days == days.value_counts().idxmax()]
target_time = pd.to_datetime(test["time"][k]) + pd.Timedelta("30min")
hour = (target_time - target_time[0].normalize()) / pd.Timedelta("1h")
pred = np.mean(preds["LSTM"], axis=0)[k, 0]
hour, true = np.asarray(hour, float), test["y"][k, 0].copy()
gap = np.flatnonzero(np.diff(hour) > 0.3) + 1      # do not draw a line across a gap
hour, true, pred = (np.insert(v, gap, np.nan) for v in (hour, true, pred))
fig, ax = plt.subplots(figsize=(10, 4))
ax.axhspan(70, 180, color=GRID, alpha=0.45, lw=0)
ax.plot(hour, true, color=BLUE, lw=2, label="Sensor value")
ax.plot(hour, pred, color=ORANGE, lw=2, ls="--", label="LSTM forecast made 30 minutes earlier")
ax.set_title(f"{TITLE}, participant {mid}, one test day (band = 70-180 mg/dL)", loc="left", color=INK)
ax.set_xlabel("Hour of day")
ax.set_ylabel("Glucose, mg/dL")
ax.legend(frameon=False)
ax.grid(axis="y", color=GRID, lw=0.8)
fig.tight_layout()
fig.savefig(DOCS / f"rq1_{tag}_example.png", dpi=150)
print(f"\nSaved to docs: rq1_{tag}_*.csv and rq1_{tag}_*.png")
