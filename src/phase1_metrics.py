#!/usr/bin/env python3

"""
    Phase 1: Extracting Time Series Properties of Glucose Levels
    Computes CGM metrics for Manual Mode (Case A) and Auto Mode (Case B).

    Metrics computed across 3 time windows (overnight, daytime, whole day):
    - % time in hyperglycemia          (CGM > 180 mg/dL)
    - % time in critical hyperglycemia (CGM > 250 mg/dL)
    - % time in healthy range          (70 <= CGM <= 180 mg/dL)
    - % time in range secondary        (70 <= CGM <= 150 mg/dL)
    - % time in hypoglycemia level 1   (CGM < 70 mg/dL)
    - % time in hypoglycemia level 2   (CGM < 54 mg/dL)
"""

import pandas as pd
import numpy as np
from datetime import timedelta

SAMPLES_PER_DAY       = 288  # 5-min intervals over 24 hours 
CGM_DATA_FILEPATH     = "../data/CGMData.csv"
INSULIN_DATA_FILEPATH = "../data/InsulinData.csv"
RESULTS_FILEPATH      = "../results/Phase1Results.csv"

def load_and_prepare(cgm_path, insulin_path):
    # Load CSVs
    cgm_df = pd.read_csv(cgm_path, low_memory=False)
    insulin_df = pd.read_csv(insulin_path, low_memory=False)

    # Parse timestamps
    cgm_df['datetime'] = pd.to_datetime(
        cgm_df['Date'] + ' ' + cgm_df['Time'], format='%m/%d/%Y %H:%M:%S'
    )
    insulin_df['datetime'] = pd.to_datetime(
        insulin_df['Date'] + ' ' + insulin_df['Time'], format='%m/%d/%Y %H:%M:%S'
    )

    # Sort to chronological order
    cgm_df = cgm_df.sort_values('datetime').reset_index(drop=True)
    insulin_df = insulin_df.sort_values('datetime').reset_index(drop=True)

    # Only keep the glucose column needed
    cgm_df = cgm_df[['datetime', 'Sensor Glucose (mg/dL)']].copy()
    cgm_df['date'] = cgm_df['datetime'].dt.date

    return cgm_df, insulin_df

def find_auto_start(insulin_df, cgm_df):
    """
        Find the earliest 'AUTO MODE ACTIVE PLGM OFF' event in the insulin data,
        then locate the nearest CGM timestamp at or after that event.
    """

    auto_events = insulin_df[insulin_df['Alarm'] == 'AUTO MODE ACTIVE PLGM OFF']
    if auto_events.empty:
        raise ValueError("No AUTO MODE ACTIVE PLGM OFF event found in insulin data.")

    auto_start_insulin = auto_events['datetime'].iloc[0]  # earliest event

    # Find first CGM reading at or after the auto-mode switch
    after = cgm_df[cgm_df['datetime'] >= auto_start_insulin]
    if after.empty:
        raise ValueError("No CGM data found at or after auto-mode start time.")

    auto_start_cgm = after['datetime'].iloc[0]
    return auto_start_cgm

def interpolate_day(day_series):
    """
        Linear interpolation for isolated missing readings.
        Days with > 20% missing (> 57 NaN out of 288) are dropped entirely.
    """
    nan_count = day_series.isna().sum()
    if nan_count > 0.20 * SAMPLES_PER_DAY:
        return None  # too much missing data — discard day
    if nan_count > 0:
        day_series = day_series.interpolate(method='linear', limit_direction='both')
    return day_series

def compute_cgm_metrics(glucose_values):
    """
    Compute 6 CGM metrics for a given glucose series.
    """
    g = glucose_values.dropna()

    hyper = (g > 180).sum() / SAMPLES_PER_DAY * 100
    hyper_crit = (g > 250).sum() / SAMPLES_PER_DAY * 100
    in_range = ((g >= 70) & (g <= 180)).sum() / SAMPLES_PER_DAY * 100
    in_range_2 = ((g >= 70) & (g <= 150)).sum() / SAMPLES_PER_DAY * 100
    hypo_l1 = (g < 70).sum() / SAMPLES_PER_DAY * 100
    hypo_l2 = (g < 54).sum() / SAMPLES_PER_DAY * 100

    return [hyper, hyper_crit, in_range, in_range_2, hypo_l1, hypo_l2]

def compute_daily_cgm_metrics(cgm_df):
    """
    For each calendar day in the dataframe, compute metrics for:
      - overnight  (00:00 - 05:59)
      - daytime    (06:00 - 23:59)
      - whole day  (00:00 - 23:59)

    Returns the mean of each metric across all days.
    """

    overnight_metrics, daytime_metrics, wholeday_metrics = [], [], []

    for day, group in cgm_df.groupby('date'):
        glucose = group.set_index('datetime')['Sensor Glucose (mg/dL)']
        glucose = interpolate_day(glucose)
        if glucose is None:
            continue  # day discarded due to missing data

        overnight_g = glucose[glucose.index.hour < 6]
        daytime_g   = glucose[glucose.index.hour >= 6]

        overnight_metrics.append(compute_cgm_metrics(overnight_g))
        daytime_metrics.append(compute_cgm_metrics(daytime_g))
        wholeday_metrics.append(compute_cgm_metrics(glucose))

    def safe_mean(lst):
        if not lst:
            return [0.0] * 6
        return np.array(lst).mean(axis=0).tolist()

    return (safe_mean(overnight_metrics) + safe_mean(daytime_metrics) + safe_mean(wholeday_metrics))

def run():
    cgm_df, insulin_df = load_and_prepare(CGM_DATA_FILEPATH, INSULIN_DATA_FILEPATH)

    auto_start = find_auto_start(insulin_df, cgm_df)
    print(f"Auto mode starts at: {auto_start}")

    manual_cgm = cgm_df[cgm_df['datetime'] < auto_start].copy()
    auto_cgm   = cgm_df[cgm_df['datetime'] >= auto_start].copy()

    print(f"Manual mode samples : {len(manual_cgm)}")
    print(f"Auto mode samples   : {len(auto_cgm)}")

    manual_output = compute_daily_cgm_metrics(manual_cgm)
    auto_output   = compute_daily_cgm_metrics(auto_cgm)

    output = np.array([manual_output, auto_output])
    output_df = pd.DataFrame(output)
    output_df.to_csv(RESULTS_FILEPATH, header=False, index=False)
    print(f"Results written to {RESULTS_FILEPATH}")
    return output_df


if __name__ == '__main__':
    run()