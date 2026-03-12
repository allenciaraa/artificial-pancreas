#!/usr/bin/env python3

"""
Phase 2: Meal / No-Meal Detection

Usage:
    # Blackbox mode (no ground truth) — original assignment format
    python phase2_test.py

    # Evaluation mode (with ground truth labels)
    python phase2_test.py --labels ../data/test_labels.csv

Arguments:
    --test      Path to test CSV (N x 24 matrix, no header). Default: ../data/test.csv
    --model     Path to trained model pickle.  Default: ../models/svm_model.pkl
    --labels    Path to ground truth labels CSV (N x 1, no header). Optional.
    --output    Path to write predictions.      Default: ../results/phase2_results.csv
"""

import argparse
import pickle
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix
)
from phase2_train import features_to_row, FEATURE_COLS

def build_feature_matrix(test_df):
    """
    Extract features from every row in the test matrix.
    Returns feature DataFrame and a mask of valid (non-skipped) row indices.
    """
    feature_rows = []
    valid_indices = []

    for idx, row in test_df.iterrows():
        ft = features_to_row(row.tolist())
        if ft is not None:
            feature_rows.append(ft)
            valid_indices.append(idx)
        else:
            print(f"  Warning: row {idx} skipped (too much missing data).")

    X = pd.DataFrame(feature_rows, columns=FEATURE_COLS)
    return X, valid_indices

def print_prediction_summary(predictions, probabilities):
    n = len(predictions)
    n_meal    = predictions.sum()
    n_no_meal = n - n_meal

    print("─" * 45)
    print("Prediction Summary")
    print("─" * 45)
    print(f"  Total samples evaluated : {n}")
    print(f"  Predicted meal          : {n_meal}  ({n_meal/n*100:.1f}%)")
    print(f"  Predicted no-meal       : {n_no_meal}  ({n_no_meal/n*100:.1f}%)")

    if probabilities is not None:
        confidence = probabilities.max(axis=1)
        low_conf = (confidence < 0.6).sum()
        print()
        print(f"  Mean confidence         : {confidence.mean():.3f}")
        print(f"  Low confidence (<0.60)  : {low_conf}  ({low_conf/n*100:.1f}%)")
    print("─" * 45)


def print_evaluation_metrics(predictions, labels):
    acc  = accuracy_score(labels, predictions)
    prec = precision_score(labels, predictions, zero_division=0)
    rec  = recall_score(labels, predictions, zero_division=0)
    f1   = f1_score(labels, predictions, zero_division=0)
    cm   = confusion_matrix(labels, predictions)

    print()
    print("─" * 45)
    print("Evaluation Metrics (vs. Ground Truth)")
    print("─" * 45)
    print(f"  Accuracy  : {acc:.3f}")
    print(f"  Precision : {prec:.3f}")
    print(f"  Recall    : {rec:.3f}")
    print(f"  F1 Score  : {f1:.3f}")
    print()
    print("  Confusion Matrix:")
    print(f"                    Pred Meal  Pred No-Meal")
    print(f"  Actual Meal       {cm[1][1]:<10} {cm[1][0]}")
    print(f"  Actual No-Meal    {cm[0][1]:<10} {cm[0][0]}")
    print("─" * 45)

def test_model(test_path, model_path, labels_path, output_path):
    print(f"\nLoading test data from : {test_path}")
    test_df = pd.read_csv(test_path, header=None)
    print(f"  Rows loaded          : {len(test_df)}")

    print("\nExtracting features...")
    X_test, valid_indices = build_feature_matrix(test_df)
    skipped = len(test_df) - len(valid_indices)
    if skipped:
        print(f"  {skipped} row(s) skipped due to missing data.")

    print(f"\nLoading model from     : {model_path}")
    with open(model_path, 'rb') as f:
        model = pickle.load(f)

    predictions = model.predict(X_test)

    probabilities = None
    if hasattr(model, 'predict_proba'):
        probabilities = model.predict_proba(X_test)

    # build full result vector 
    # default 0 for any skipped rows
    result = np.zeros(len(test_df), dtype=int)
    for i, idx in enumerate(valid_indices):
        result[idx] = predictions[i]

    print_prediction_summary(predictions, probabilities)

    if labels_path is not None:
        print(f"\nLoading labels from    : {labels_path}")
        labels = pd.read_csv(labels_path, header=None).iloc[:, 0].values
        valid_labels = labels[valid_indices]
        print_evaluation_metrics(predictions, valid_labels)

    results_df = pd.DataFrame(result)
    results_df.to_csv(output_path, index=False, header=False)
    print(f"\nPredictions written to : {output_path}\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Meal / No-Meal Detection — Inference')
    parser.add_argument('--test', default='../data/test.csv', help='Path to test CSV')
    parser.add_argument('--model', default='../models/svm_model.pkl', help='Path to model pickle')
    parser.add_argument('--labels', default=None, help='Path to ground truth labels (optional)')
    parser.add_argument('--output', default='../results/Phase2Results.csv', help='Path to write predictions')
    args = parser.parse_args()

    test_model(
        test_path=args.test,
        model_path=args.model,
        labels_path=args.labels,
        output_path=args.output
    )