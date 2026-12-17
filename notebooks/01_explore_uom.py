from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "t1d_uom" / "Glucose Data"
(ROOT / "docs").mkdir(exist_ok=True)


def load(path):
    df = pd.read_csv(path)
    # British date format: day/month/year
    df["time"] = pd.to_datetime(df["bg_ts"], format="%d/%m/%Y %H:%M")
    df["glucose"] = df["value"] * 18  # mmol/L -> mg/dL
    return df.sort_values("time")


# 1. Summary of all participants
rows = []
for path in sorted(DATA.glob("UoMGlucose*.csv")):
    df = load(path)
    step = df["time"].drop_duplicates().diff().dt.total_seconds() / 60
    rows.append({
        "id": path.stem.replace("UoMGlucose", ""),
        "rows": len(df),
        "days": (df["time"].max() - df["time"].min()).days,
        "step_min": step.median(),
        "gaps_over_30min": int((step > 30).sum()),
        "duplicates": int(df["time"].duplicated().sum()),
        "min": round(df["glucose"].min()),
        "max": round(df["glucose"].max()),
        "below_70_%": round((df["glucose"] < 70).mean() * 100, 1),
        "above_180_%": round((df["glucose"] > 180).mean() * 100, 1),
    })
summary = pd.DataFrame(rows)
print(summary.to_string(index=False))
summary.to_csv(ROOT / "docs" / "uom_summary.csv", index=False)

# 2. One day of one participant
df = load(DATA / "UoMGlucose2310.csv")
day = df["time"].dt.date.value_counts().idxmax()  # day with most readings
one = df[df["time"].dt.date == day]

fig, ax = plt.subplots(figsize=(10, 4))
ax.axhspan(70, 180, color="green", alpha=0.1, label="Target range 70-180")
ax.plot(one["time"].dt.hour + one["time"].dt.minute / 60, one["glucose"], marker=".", ms=4)
ax.set(title=f"T1D-UOM, participant 2310, {day}",
       xlabel="Hour of day", ylabel="Glucose, mg/dL", xlim=(0, 24))
ax.set_xticks(range(0, 25, 3))
ax.legend()
fig.tight_layout()
fig.savefig(ROOT / "docs" / "uom_one_day.png", dpi=150)
print("Saved: docs/uom_summary.csv, docs/uom_one_day.png")
