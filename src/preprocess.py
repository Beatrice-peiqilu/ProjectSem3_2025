from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw_data.csv"
PROCESSED_PATH = ROOT / "data" / "processed_data.csv"
STATS_PATH = ROOT / "data" / "statistics_summary.csv"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# The Open-Meteo CSV has three metadata rows before the header.
df = pd.read_csv(RAW_PATH, skiprows=3)
df.columns = [str(col).strip() for col in df.columns]

def find_column(prefix):
    for col in df.columns:
        if col.startswith(prefix):
            return col
    raise ValueError(f"Missing column starting with: {prefix}")

rename_map = {
    find_column("time"): "timestamp",
    find_column("temperature_2m"): "temperature",
    find_column("relative_humidity_2m"): "humidity",
    find_column("soil_moisture_0_to_7cm"): "soil_moisture",
}
df = df.rename(columns=rename_map)
df = df[["timestamp", "soil_moisture", "temperature", "humidity"]].copy()

df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
value_cols = ["soil_moisture", "temperature", "humidity"]

for col in value_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=["timestamp"]).sort_values("timestamp")
df = df.drop_duplicates(subset=["timestamp"]).reset_index(drop=True)

for col in value_cols:
    df[col] = df[col].interpolate(method="linear").ffill().bfill()

def clip_outliers(series):
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0:
        return series.copy()
    return series.clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)

raw_clean = df.copy()
for col in value_cols:
    raw_clean[col] = clip_outliers(raw_clean[col])

denoised = raw_clean.copy()
for col in value_cols:
    denoised[col] = raw_clean[col].rolling(
        window=5, center=True, min_periods=1
    ).median()

scaler = MinMaxScaler()
normalized_values = scaler.fit_transform(denoised[value_cols])
normalized = pd.DataFrame(normalized_values, columns=value_cols)
normalized.insert(0, "timestamp", denoised["timestamp"])

processed = pd.DataFrame({"timestamp": denoised["timestamp"]})
for col in value_cols:
    processed[f"{col}_raw"] = raw_clean[col]
    processed[f"{col}_denoised"] = denoised[col]
    processed[f"{col}_norm"] = normalized[col]

processed.to_csv(PROCESSED_PATH, index=False)

summary_rows = []
for col in value_cols:
    summary_rows.append({
        "variable": col,
        "mean": raw_clean[col].mean(),
        "std": raw_clean[col].std(),
        "min": raw_clean[col].min(),
        "max": raw_clean[col].max(),
    })
stats = pd.DataFrame(summary_rows)
stats.to_csv(STATS_PATH, index=False)

def plot_time_series(data, columns, labels, title, output_path):
    fig, axes = plt.subplots(len(columns), 1, figsize=(12, 8), sharex=True)
    if len(columns) == 1:
        axes = [axes]
    for ax, col, label in zip(axes, columns, labels):
        ax.plot(data["timestamp"], data[col], linewidth=1.5)
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    axes[0].set_title(title)
    axes[-1].set_xlabel("Time")
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)

plot_time_series(
    raw_clean,
    value_cols,
    ["Soil Moisture", "Temperature", "Relative Humidity"],
    "Raw Time Series",
    FIG_DIR / "01_raw_timeseries.png",
)

plot_time_series(
    denoised,
    value_cols,
    ["Soil Moisture", "Temperature", "Relative Humidity"],
    "Denoised Time Series",
    FIG_DIR / "02_denoised_timeseries.png",
)

plot_time_series(
    normalized,
    value_cols,
    ["Soil Moisture (Normalized)", "Temperature (Normalized)", "Relative Humidity (Normalized)"],
    "Normalized Time Series",
    FIG_DIR / "03_normalized_timeseries.png",
)

print("Rows:", len(processed))
print("Time range:", processed["timestamp"].min(), "to", processed["timestamp"].max())
print("\nStatistics:")
print(stats.to_string(index=False))
print("\nSaved:", PROCESSED_PATH)
print("Saved:", STATS_PATH)
print("Saved figures:", FIG_DIR)