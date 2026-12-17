from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "shanghai" / "Shanghai_T2DM"
(ROOT / "docs").mkdir(exist_ok=True)


def load(path):
    df = pd.read_excel(path)
    # Find the CGM column by name: spelling may differ between files
    cgm = [c for c in df.columns if str(c).strip().upper().startswith("CGM")]
    if "Date" not in df.columns or not cgm:
        raise ValueError(f"unexpected columns: {list(df.columns)}")
    out = pd.DataFrame({
        "time": pd.to_datetime(df["Date"], errors="coerce"),
        "glucose": pd.to_numeric(df[cgm[0]], errors="coerce"),
    })
    return out.dropna().sort_values("time")


# 1. Summary of all recordings
paths = sorted(p for p in DATA.iterdir()
               if p.suffix.lower() in (".xls", ".xlsx") and not p.name.startswith(("~", ".")))
if not paths:
    raise SystemExit(f"No Excel files in {DATA}")

rows, records, failed = [], {}, []
for path in paths:
    try:
        df = load(path)
        if df.empty:
            raise ValueError("no valid CGM values")
    except Exception as err:
        failed.append((path.name, err))
        continue
    records[path.stem] = df
    step = df["time"].diff().dt.total_seconds() / 60
    rows.append({
        "record": path.stem,
        "patient": path.stem.split("_")[0],
        "rows": len(df),
        "days": round((df["time"].max() - df["time"].min()).total_seconds() / 86400, 1),
        "step_min": step.median(),
        "gaps_over_30min": int((step > 30).sum()),
        "duplicates": int(df["time"].duplicated().sum()),
        "min": round(df["glucose"].min()),
        "max": round(df["glucose"].max()),
        "below_70_%": round((df["glucose"] < 70).mean() * 100, 1),
        "above_180_%": round((df["glucose"] > 180).mean() * 100, 1),
    })

print(f"Excel files: {len(paths)}, read: {len(rows)}, failed: {len(failed)}")
for name, err in failed:
    print("  FAILED", name, "-", err)
if not rows:
    raise SystemExit("No files could be read")

summary = pd.DataFrame(rows)
summary.to_csv(ROOT / "docs" / "shanghai_t2dm_summary.csv", index=False)
print("Patients:", summary["patient"].nunique(), "| CGM values:", summary["rows"].sum())
print(summary.drop(columns=["record", "patient"]).describe().loc[["min", "50%", "max"]].round(1).to_string())

# 2. One day of the first recording
name = summary["record"].iloc[0]
df = records[name]
day = df["time"].dt.date.value_counts().idxmax()  # day with most readings
one = df[df["time"].dt.date == day]

fig, ax = plt.subplots(figsize=(10, 4))
ax.axhspan(70, 180, color="green", alpha=0.1, label="Target range 70-180")
ax.plot(one["time"].dt.hour + one["time"].dt.minute / 60, one["glucose"], marker=".", ms=5)
ax.set(title=f"ShanghaiT2DM, patient {name.split('_')[0]}, {day}",
       xlabel="Hour of day", ylabel="Glucose, mg/dL", xlim=(0, 24))
ax.set_xticks(range(0, 25, 3))
ax.legend()
fig.tight_layout()
fig.savefig(ROOT / "docs" / "shanghai_one_day.png", dpi=150)
print("Saved: docs/shanghai_t2dm_summary.csv, docs/shanghai_one_day.png")
