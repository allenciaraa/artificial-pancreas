#!/usr/bin/env python3
"""
Phase 2: Meal / No-Meal Detection — Training
Trains an SVM classifier on CGM data from multiple subjects.
"""

import pickle
import numpy as np
import pandas as pd
from datetime import timedelta
from scipy.stats import skew
from scipy.fft import fft
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

MEAL_WINDOW_SAMPLES    = 30   # 2h30m at 5-min intervals
NO_MEAL_WINDOW_SAMPLES = 24   # 2h    at 5-min intervals
MISSING_THRESHOLD      = 0.10 # drop window if >10% samples are NaN

CGM_DATA_FILEPATH     = "../data/CGMData.csv"
CGM_PT2_FILEPATH      = "../data/CGM_patient2.csv"
INSULIN_DATA_FILEPATH = "../data/InsulinData.csv"
INSULIN_PT2_FILEPATH  = "../data/Insulin_patient2.csv"
MODEL_FILEPATH        = "../models/svm_model.pkl"

# ===============================================
#            Feature Extraction
# ===============================================

def extract_features(glucose_series):
    """
        Extract features from a glucose window (list of floats).
        Works identically for meal (30 samples) and no-meal (24 samples) windows
        so that train and test always compute the same feature space.

        Features:
        1. Glucose range (max - min)               — amplitude of excursion
        2. Time to peak (idx of max - idx of min)  — shape discriminator
        3. Area under curve (trapezoidal)          — carbohydrate load proxy
        4. Max rate of rise (max first derivative) — post-meal spike steepness
        5. Skewness                                — asymmetry of the window
        6. FFT dominant frequency (excl. DC)       — periodic vs. flat signal
    """
    arr = np.array(glucose_series, dtype=float)

    nan_count = np.isnan(arr).sum()
    if nan_count > MISSING_THRESHOLD * len(arr):
        return None  # missing data

    # Fill residual NaNs with linear interpolation
    if nan_count > 0:
        s = pd.Series(arr).interpolate(method='linear', limit_direction='both')
        arr = s.values

    g_max   = arr.max()
    g_min   = arr.min()
    g_range = g_max - g_min

    max_idx = int(np.argmax(arr))
    min_idx = int(np.argmin(arr))
    time_to_peak = max_idx - min_idx

    auc = np.trapezoid(arr)

    diffs = np.diff(arr)
    max_rate_of_rise = diffs.max() if len(diffs) > 0 else 0.0

    skewness = float(skew(arr))

    fft_vals = np.abs(fft(arr))
    
    # Exclude DC component (index 0); find dominant frequency index
    dominant_freq = float(np.argmax(fft_vals[1:]) + 1)

    return {
        'range': g_range,
        'time_to_peak': time_to_peak,
        'auc': auc,
        'max_rate_of_rise': max_rate_of_rise,
        'skewness': skewness,
        'dominant_freq': dominant_freq,
    }

def features_to_row(glucose_series):
    """Return features as an ordered list for DataFrame construction."""

    ft = extract_features(glucose_series)
    if ft is None:
        return None
    return [ft['range'], ft['time_to_peak'], ft['auc'],
            ft['max_rate_of_rise'], ft['skewness'], ft['dominant_freq']]

FEATURE_COLS = ['range', 'time_to_peak', 'auc', 'max_rate_of_rise', 'skewness', 'dominant_freq']

# ===============================================
#              Meal Data Extraction
# ===============================================

def find_next_meal_idx(df, start_idx):
    for i in range(start_idx + 1, len(df)):
        val = df.loc[i, 'BWZ Carb Input (grams)']
        if not pd.isna(val) and val != 0:
            return i
    return None


def get_cgm_window(cgm_df, start, end, expected_len):
    mask = (cgm_df['Datetime'] >= start) & (cgm_df['Datetime'] <= end)
    window = cgm_df.loc[mask, 'Sensor Glucose (mg/dL)'].tolist()
    if len(window) != expected_len:
        return None
    return window

def create_feature_df(insulin_df, cgm_df):
    """
        Extract meal and no-meal windows and their features.
        Returns a DataFrame with feature columns + 'label' (1=meal, 0=no meal).
    """
    rows = []

    curr_meal_idx = find_next_meal_idx(insulin_df, 0)

    while curr_meal_idx is not None:
        next_meal_idx = find_next_meal_idx(insulin_df, curr_meal_idx)

        curr_meal = insulin_df.iloc[curr_meal_idx]
        curr_time = curr_meal['Datetime']

        if next_meal_idx is not None:
            next_time = insulin_df.iloc[next_meal_idx]['Datetime']
            gap_hours = (next_time - curr_time).total_seconds() / 3600
        else:
            gap_hours = 999  # no next meal

        if gap_hours >= 2:
            meal_start = curr_time - timedelta(minutes=30)
            meal_end   = curr_time + timedelta(hours=2)

            window = get_cgm_window(cgm_df, meal_start, meal_end, MEAL_WINDOW_SAMPLES)
            if window is not None:
                ft = features_to_row(window)
                if ft is not None:
                    rows.append(ft + [1])  # label = 1 (meal)

            # No-meal windows in the gap between this meal and the next
            no_meal_start = meal_end
            while True:
                if next_meal_idx is not None:
                    time_left = (next_time - no_meal_start).total_seconds() / 3600
                    if time_left < 2:
                        break
                nm_end = no_meal_start + timedelta(hours=2)
                window = get_cgm_window(cgm_df, no_meal_start, nm_end, NO_MEAL_WINDOW_SAMPLES)
                if window is not None:
                    ft = features_to_row(window)
                    if ft is not None:
                        rows.append(ft + [0])  # label = 0 (no meal)
                no_meal_start = nm_end
                if next_meal_idx is None:
                    break

        curr_meal_idx = next_meal_idx

    cols = FEATURE_COLS + ['label']
    return pd.DataFrame(rows, columns=cols)

# ===============================================
#                   Training
# ===============================================
def load_subject(cgm_path, insulin_path):
    insulin_df = pd.read_csv(insulin_path, low_memory=False).iloc[::-1].reset_index(drop=True)
    insulin_df['Datetime'] = pd.to_datetime(insulin_df['Date'] + ' ' + insulin_df['Time'])

    cgm_df = pd.read_csv(cgm_path, low_memory=False).iloc[::-1].reset_index(drop=True)
    cgm_df['Datetime'] = pd.to_datetime(cgm_df['Date'] + ' ' + cgm_df['Time'])

    return create_feature_df(insulin_df, cgm_df)


def train_and_evaluate():
    # Load all subjects
    subjects = [
        (CGM_DATA_FILEPATH, INSULIN_DATA_FILEPATH),
        (CGM_PT2_FILEPATH, INSULIN_PT2_FILEPATH),
    ]

    all_features = pd.concat(
        [load_subject(cgm, ins) for cgm, ins in subjects],
        ignore_index=True
    )

    print(f"Total samples  : {len(all_features)}")
    print(f"  Meal         : {(all_features['label'] == 1).sum()}")
    print(f"  No-meal      : {(all_features['label'] == 0).sum()}")
    print()

    X = all_features[FEATURE_COLS].values
    y = all_features['label'].values

    # Pipeline: scale features then SVM
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svm',    SVC(kernel='rbf', C=1.0, gamma='scale', probability=True))
    ])

    # k-fold cross validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(pipeline, X, y, cv=cv, scoring='accuracy')

    print("5-Fold Cross-Validation Results:")
    print(f"  Accuracy per fold : {[f'{s:.3f}' for s in cv_scores]}")
    print(f"  Mean accuracy     : {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
    print()

    # Train final model on all data
    pipeline.fit(X, y)

    with open(MODEL_FILEPATH, 'wb') as f:
        pickle.dump(pipeline, f)

    print(f"Model saved to {MODEL_FILEPATH}")
    return pipeline


if __name__ == '__main__':
    train_and_evaluate()
