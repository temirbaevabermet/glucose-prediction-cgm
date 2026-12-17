"""Compare CGM sensor values with fingerstick values (CBG) in ShanghaiT2DM."""
from pathlib import Path
import warnings
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "shanghai" / "Shanghai_T2DM"

MIN_PAIRS = 5    # fewer pairs: not enough evidence
MAX_BIAS = -20   # mg/dL: sensor reads too low if median difference is below this


def find(df, prefix):
    """Return the first column whose name starts with prefix, or None."""
    return next((c for c in df.columns if str(c).strip().upper().startswith(prefix)), None)


rows, all_pairs, skipped = [], [], []
for path in sorted(DATA.glob("*.xls*")):
    if path.name.startswith(("~", ".")):
        continue
    df = pd.read_excel(path)
    cgm, cbg = find(df, "CGM"), find(df, "CBG")
    if cgm is None or cbg is None:
        skipped.append(path.name)
        continue
    # Keep only rows where both measurements exist
    pairs = pd.DataFrame({
        "cgm": pd.to_numeric(df[cgm], errors="coerce"),
        "cbg": pd.to_numeric(df[cbg], errors="coerce"),
    }).dropna()
    pairs["diff"] = pairs["cgm"] - pairs["cbg"]
    all_pairs.append(pairs)
    median = pairs["diff"].median() if len(pairs) else float("nan")
    enough = len(pairs) >= MIN_PAIRS
    rows.append({
        "record": path.stem,
        "pairs": len(pairs),
        "median_diff": round(median, 1),
        "status": "too few pairs" if not enough else "reads low" if median <= MAX_BIAS else "ok",
    })

if not rows:
    raise SystemExit(f"Nothing to check in {DATA}")

result = pd.DataFrame(rows).sort_values("median_diff")
(ROOT / "docs").mkdir(exist_ok=True)
result.to_csv(ROOT / "docs" / "shanghai_sensor_bias.csv", index=False)

pairs = pd.concat(all_pairs)
low = pairs[pairs["cgm"] < 70]
print(f"Records: {len(result)}, skipped: {len(skipped)} {skipped or ''}")
print(result["status"].value_counts().to_string())
print(f"\nAll pairs: {len(pairs)}, median CGM - CBG: {pairs['diff'].median():.1f} mg/dL")
print(f"Pairs with CGM < 70: {len(low)}, of them CBG >= 70: {(low['cbg'] >= 70).sum()}")
print("\nLowest 10 records:")
print(result.head(10).to_string(index=False))
print("\nSaved: docs/shanghai_sensor_bias.csv")
