"""Loading, cleaning and splitting CGM data (the same steps for both datasets)."""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STEP = "15min"               # common time step
WINDOW = 12                  # input: 12 values = 3 hours
HORIZONS = {30: 2, 60: 4}    # minutes -> number of 15-minute steps ahead
LOW, HIGH = 39, 501          # possible sensor range, mg/dL


def read_uom(path):
    """T1D-UOM: one CSV file per participant, values in mmol/L."""
    df = pd.read_csv(path)
    return pd.DataFrame({"time": pd.to_datetime(df["bg_ts"], format="%d/%m/%Y %H:%M"),
                         "glucose": df["value"] * 18})


def read_shanghai(path):
    """ShanghaiT2DM: one Excel file per recording, values in mg/dL."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df = pd.read_excel(path)
    cgm = next(c for c in df.columns if str(c).strip().upper().startswith("CGM"))
    return pd.DataFrame({"time": pd.to_datetime(df["Date"], errors="coerce"),
                         "glucose": pd.to_numeric(df[cgm], errors="coerce")}).dropna()


def clean(df):
    """Remove impossible values, merge repeated times, put on a 15-minute grid."""
    df = df[df["glucose"].between(LOW, HIGH)]
    s = df.groupby("time")["glucose"].mean().sort_index()
    # Every grid point takes the last value known at that moment (never a future one).
    # Gaps stay empty, so no value is invented.
    return s.resample(STEP, label="right", closed="right").last()


def make_windows(s):
    """Return inputs X, targets y (30 and 60 min), part (train/val/test) and forecast time."""
    last = max(HORIZONS.values())
    if len(s) < WINDOW + last:
        return None
    w = np.lib.stride_tricks.sliding_window_view(s.to_numpy(), WINDOW + last)
    pos = np.arange(len(w))
    ok = ~np.isnan(w).any(axis=1)            # skip windows that touch a gap
    w, pos = w[ok], pos[ok]
    start, end = s.index[pos], s.index[pos + WINDOW + last - 1]
    length = s.index[-1] - s.index[0]
    t70, t80 = s.index[0] + length * 0.7, s.index[0] + length * 0.8
    # Split by time. Windows that cross a border are dropped, so parts never overlap.
    part = np.select([end <= t70, (start > t70) & (end <= t80), start > t80],
                     ["train", "val", "test"], "none")
    y = np.stack([w[:, WINDOW + h - 1] for h in HORIZONS.values()], axis=1)
    return w[:, :WINDOW], y, part, s.index[pos + WINDOW - 1].to_numpy()


def load_dataset(name, skip_low_sensor=False):
    """name: 't1d' (T1D-UOM) or 't2d' (ShanghaiT2DM). Returns a dict of parts."""
    if name == "t1d":
        files = sorted((ROOT / "data" / "t1d_uom" / "Glucose Data").glob("UoMGlucose*.csv"))
        read, person = read_uom, lambda p: p.stem[-4:]
    else:
        files = sorted(p for p in (ROOT / "data" / "shanghai" / "Shanghai_T2DM").glob("*.xls*")
                       if not p.name.startswith(("~", ".")))
        read, person = read_shanghai, lambda p: p.stem.split("_")[0]
        if skip_low_sensor:      # list made by 03_check_sensor_bias.py
            bias = pd.read_csv(ROOT / "docs" / "shanghai_sensor_bias.csv")
            low = set(bias.loc[bias["status"] == "reads low", "record"])
            files = [p for p in files if p.stem not in low]
    if not files:
        raise SystemExit(f"No data files found for '{name}'. Check the data folder.")
    out = {k: {"X": [], "y": [], "who": [], "time": []} for k in ("train", "val", "test")}
    for path in files:
        result = make_windows(clean(read(path)))
        if result is None:
            continue
        X, y, part, time = result
        for k, d in out.items():
            m = part == k
            d["X"].append(X[m])
            d["y"].append(y[m])
            d["time"].append(time[m])
            d["who"].append(np.full(m.sum(), person(path)))
    return {k: {n: np.concatenate(v) for n, v in d.items()} for k, d in out.items()}
