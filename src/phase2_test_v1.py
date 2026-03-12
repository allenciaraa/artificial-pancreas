#!/usr/bin/env python3

"""
    Phase 2: Meal / No-Meal Detection — Inference
    Reads test.csv (N x 24 matrix), extracts features, and outputs Result.csv (N x 1).
"""


import pickle
import numpy as np
import pandas as pd
from phase2_train import features_to_row, FEATURE_COLS

RESULTS_PATH = "../results/Phase2Results.csv"
MODEL_PATH = "../models/svm_model.pkl"
TEST_PATH = "../data/test.csv"
CGM_PATH = '../data/CGMData.csv'

cgm_df = pd.read_csv(CGM_PATH, low_memory=False).iloc[::-1].reset_index(drop=True)
cgm_df['Datetime'] = pd.to_datetime(cgm_df['Date'] + ' ' + cgm_df['Time'])

glucose = cgm_df['Sensor Glucose (mg/dL)'].dropna().reset_index(drop=True)
windows = [glucose[i:i+24].tolist() for i in range(0, len(glucose)-24, 24)]
pd.DataFrame(windows).to_csv(TEST_PATH, index=False, header=False)
print(f"Generated {len(windows)} test windows")

def test_model():
    test_df = pd.read_csv(TEST_PATH, header=None)

    feature_rows = []
    valid_indices = []

    for idx, row in test_df.iterrows():
        glucose_series = row.tolist()
        ft = features_to_row(glucose_series)
        if ft is not None:
            feature_rows.append(ft)
            valid_indices.append(idx)
        else:
            print(f"Warning: row {idx} has too much missing data and was skipped.")

    X_test = pd.DataFrame(feature_rows, columns=FEATURE_COLS)

    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)

    predictions = model.predict(X_test)

    # result vector -- default to 0 for any skipped rows
    result = np.zeros(len(test_df), dtype=int)
    for i, idx in enumerate(valid_indices):
        result[idx] = predictions[i]

    results_df = pd.DataFrame(result, columns=['Prediction'])
    results_df.to_csv(RESULTS_PATH, index=False, header=False)
    print(f"Results written to {RESULTS_PATH} ({predictions.sum()} meal, "
          f"{(predictions == 0).sum()} no-meal out of {len(predictions)} valid samples)")


if __name__ == '__main__':
    test_model()