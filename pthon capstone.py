"""
energy_dashboard.py
Simple end-to-end campus energy dashboard (easy, runnable).
Creates sample CSVs if /data/ is empty. Produces:
 - output/cleaned_energy_data.csv
 - output/building_summary.csv
 - output/summary.txt
 - output/dashboard.png
Requires: pandas, matplotlib, numpy
"""

import os
from pathlib import Path
import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

# -----------------------
# Setup
# -----------------------
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
DATA_DIR = Path("data")
OUT_DIR = Path("output")
DATA_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)

# -----------------------
# Helper: create sample data if none present
# -----------------------
def create_sample_csvs(n_buildings=3, months=2):
    if any(DATA_DIR.glob("*.csv")):
        logging.info("CSV files found in /data/ — skipping sample generation.")
        return
    logging.info("No CSVs found. Creating sample CSV files in /data/ ...")
    rng = pd.date_range(end=pd.Timestamp.now().floor('H'), periods=24*30*months, freq="H")
    for b in range(1, n_buildings + 1):
        df = pd.DataFrame({
            "timestamp": rng,
            # base consumption + some daily pattern + noise
            "kwh": (50 + 10*b) * (1 + 0.2*np.sin(2*np.pi*(rng.hour/24))) + np.random.randn(len(rng))*5
        })
        # some CSVs might lack building name -> file name used
        fname = DATA_DIR / f"building_{b}.csv"
        df.to_csv(fname, index=False)
    logging.info("Sample CSVs created.")

create_sample_csvs()

# -----------------------
# Task 1: Data Ingestion & Validation
# -----------------------
def ingest_all_csvs(data_dir: Path) -> pd.DataFrame:
    csv_files = sorted(data_dir.glob("*.csv"))
    master = []
    if not csv_files:
        logging.warning("No CSV files found in data directory.")
    for f in csv_files:
        try:
            # robust read: skip bad lines, try parsing timestamp
            df = pd.read_csv(f, on_bad_lines='skip')
            # ensure timestamp column exists:
            if "timestamp" not in df.columns:
                # try to infer from first column:
                df = df.rename(columns={df.columns[0]: "timestamp"})
            # add building metadata from filename if not present
            if "building" not in df.columns:
                # derive building name from filename
                building_name = f.stem
                df["building"] = building_name
            # parse timestamp to datetime
            df["timestamp"] = pd.to_datetime(df["timestamp"], errors='coerce')
            # coerce kwh column name variants
            if "kwh" not in df.columns:
                # try variants
                for alt in ["kW", "kWh", "energy", "consumption"]:
                    if alt in df.columns:
                        df = df.rename(columns={alt: "kwh"})
                        break
            # drop rows with bad timestamp or kwh
            before = len(df)
            df = df.dropna(subset=["timestamp"])  # require timestamp
            if "kwh" in df.columns:
                df["kwh"] = pd.to_numeric(df["kwh"], errors='coerce')
                df = df.dropna(subset=["kwh"])
            else:
                logging.warning(f"{f.name} has no 'kwh' column — skipping.")
                continue
            after = len(df)
            if after < before:
                logging.info(f"Dropped {before-after} invalid rows from {f.name}")
            master.append(df[["timestamp", "building", "kwh"]])
        except FileNotFoundError:
            logging.error(f"File not found: {f}")
        except Exception as e:
            logging.error(f"Failed to read {f.name}: {e}")
    if master:
        df_combined = pd.concat(master, ignore_index=True)
        # sort
        df_combined = df_combined.sort_values("timestamp").reset_index(drop=True)
        return df_combined
    else:
        return pd.DataFrame(columns=["timestamp", "building", "kwh"])

df = ingest_all_csvs(DATA_DIR)
if df.empty:
    logging.error("No valid data available after ingestion. Exiting.")
    raise SystemExit

# -----------------------
# Basic cleaning & enrichment
# -----------------------
df["timestamp"] = pd.to_datetime(df["timestamp"])
# set timezone-naive to UTC for consistency (or drop tz)
df["timestamp"] = df["timestamp"].dt.tz_localize(None)
# round timestamps to hour
df["timestamp"] = df["timestamp"].dt.round("H")
# remove negative or absurd kwh values
df = df[(df["kwh"] >= 0) & (df["kwh"] < 1e6)].copy()

# persist cleaned combined data
cleaned_path = OUT_DIR / "cleaned_energy_data.csv"
df.to_csv(cleaned_path, index=False)
logging.info(f"Cleaned combined data saved to {cleaned_path}")

# -----------------------
# Task 2: Aggregation Functions
# -----------------------
def calculate_daily_totals(df_in: pd.DataFrame) -> pd.DataFrame:
    tmp = df_in.set_index("timestamp").groupby("building")["kwh"].resample("D").sum().reset_index()
    tmp = tmp.rename(columns={"kwh": "daily_kwh"})
    return tmp

def calculate_weekly_aggregates(df_in: pd.DataFrame) -> pd.DataFrame:
    tmp = df_in.set_index("timestamp").groupby("building")["kwh"].resample("W-MON").sum().reset_index()
    tmp = tmp.rename(columns={"kwh": "weekly_kwh"})
    return tmp

def building_wise_summary(df_in: pd.DataFrame) -> pd.DataFrame:
    agg = df_in.groupby("building")["kwh"].agg(['sum', 'mean', 'min', 'max', 'std']).reset_index()
    agg = agg.rename(columns={"sum": "total_kwh", "mean": "mean_kwh", "min": "min_kwh", "max": "max_kwh", "std": "std_kwh"})
    return agg

daily = calculate_daily_totals(df)
weekly = calculate_weekly_aggregates(df)
summary_df = building_wise_summary(df)

# persist building summary
summary_path = OUT_DIR / "building_summary.csv"
summary_df.to_csv(summary_path, index=False)
logging.info(f"Building summary saved to {summary_path}")

# -----------------------
# Task 3: OOP modeling (simple)
# -----------------------
class MeterReading:
    def __init__(self, timestamp: pd.Timestamp, kwh: float):
        self.timestamp = pd.to_datetime(timestamp)
        self.kwh = float(kwh)

class Building:
    def __init__(self, name):
        self.name = name
        self.readings = []  # list of MeterReading

    def add_reading(self, timestamp, kwh):
        self.readings.append(MeterReading(timestamp, kwh))

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame([{"timestamp": r.timestamp, "kwh": r.kwh} for r in self.readings])

    def total(self) -> float:
        return sum(r.kwh for r in self.readings)

    def peak(self):
        if not self.readings:
            return None
        r = max(self.readings, key=lambda x: x.kwh)
        return r.timestamp, r.kwh

# Build Building objects from summary
buildings = {}
for bname, g in df.groupby("building"):
    b = Building(bname)
    for _, row in g.iterrows():
        b.add_reading(row["timestamp"], row["kwh"])
    buildings[bname] = b

# -----------------------
# Task 4: Visualization (Matplotlib) — Trend line, Bar chart, Scatter
# -----------------------
plt.style.use('classic')  # simple default style, colors left to matplotlib defaults
fig, axes = plt.subplots(3, 1, figsize=(10, 14), constrained_layout=True)

# 1) Trend Line — daily consumption over time for all buildings
for bname, g in daily.groupby("building"):
    axes[0].plot(g["timestamp"], g["daily_kwh"], label=bname)
axes[0].set_title("Daily Energy Consumption by Building")
axes[0].set_ylabel("kWh/day")
axes[0].legend()
axes[0].grid(True)

# 2) Bar Chart — average weekly usage across buildings
avg_week = weekly.groupby("building")["weekly_kwh"].mean().sort_values(ascending=False)
axes[1].bar(avg_week.index, avg_week.values)
axes[1].set_title("Average Weekly Energy Use (per building)")
axes[1].set_ylabel("kWh/week")
axes[1].set_xticklabels(avg_week.index, rotation=45, ha='right')
axes[1].grid(axis='y')

# 3) Scatter Plot — peak-hour consumption vs time (top N peaks)
# get all readings and take top 100 peaks
top_peaks = df.sort_values("kwh", ascending=False).head(100)
axes[2].scatter(top_peaks["timestamp"], top_peaks["kwh"])
axes[2].set_title("Top 100 Peak Hour Readings (timestamp vs kWh)")
axes[2].set_ylabel("kWh")
axes[2].tick_params(axis='x', rotation=45)
axes[2].grid(True)

png_path = OUT_DIR / "dashboard.png"
fig.suptitle("Campus Energy Dashboard", fontsize=16)
fig.savefig(png_path, dpi=150)
logging.info(f"Dashboard image saved to {png_path}")
plt.close(fig)

# -----------------------
# Task 5: Persistence + Executive Summary (text)
# -----------------------
total_campus = df["kwh"].sum()
highest_building = summary_df.sort_values("total_kwh", ascending=False).iloc[0]
# when is peak load time?
peak_row = df.loc[df["kwh"].idxmax()]
peak_time = peak_row["timestamp"]
peak_value = peak_row["kwh"]

summary_lines = [
    f"Campus Energy Summary - Generated: {datetime.now().isoformat()}",
    "----------------------------------------------------------",
    f"Total campus consumption (kWh): {total_campus:,.2f}",
    f"Highest consuming building: {highest_building['building']} — {highest_building['total_kwh']:.2f} kWh total",
    f"Peak single reading: {peak_value:.2f} kWh at {peak_time}",
    "",
    "Top trends:",
    f"- Average daily consumption per building: see output/building_summary.csv",
    f"- Weekly trends and daily totals saved to {OUT_DIR}",
    "",
    "Notes:",
    "- Data was cleaned: invalid timestamps and kWh rows removed.",
    "- Dashboard (3 charts) saved as output/dashboard.png",
]

summary_txt_path = OUT_DIR / "summary.txt"
with open(summary_txt_path, "w") as fh:
    fh.write("\n".join(summary_lines))

logging.info(f"Summary written to {summary_txt_path}")

# Print a short console report
print("\n".join(summary_lines[:6]))
print("\nFiles produced:")
for p in [cleaned_path, summary_path, summary_txt_path, png_path]:
    print(" -", p)

# End of script
