
from pathlib import Path

import pandas as pd
import yaml
import numpy as np

from src.mp109.cleaning import clean_data


ROOT_DIR = Path(__file__).resolve().parents[2]

TRAIN_PATH = ROOT_DIR / "data" / "raw" / "train.csv"
LATER_PATH = ROOT_DIR / "data" / "raw" / "later.csv"
PARAMS_PATH = ROOT_DIR / "params.yaml"

NUMERIC_FEATURES = [
    "age_years",
    "km_driven",
    "engine_cc",
    "owners",
    "service_records",
    "accidents",
]


def calculate_psi(reference, current, bins=10):
    """
    Calculate PSI using quantile bins derived from the reference data.
    Missing numeric values are imputed with the reference median
    for this distribution comparison.
    """

    reference = pd.Series(reference, dtype="float64")
    current = pd.Series(current, dtype="float64")

    median = reference.median()

    reference = reference.fillna(median)
    current = current.fillna(median)

    # Create 10 quantile bins using reference data only.
    _, edges = pd.qcut(
        reference,
        q=bins,
        retbins=True,
        duplicates="drop"
    )

    # Extend outer boundaries to include all future observations.
    edges[0] = -np.inf
    edges[-1] = np.inf

    reference_counts = pd.cut(
        reference, bins=edges, include_lowest=True
    ).value_counts(sort=False)

    current_counts = pd.cut(
        current, bins=edges, include_lowest=True
    ).value_counts(sort=False)

    epsilon = 1e-6

    reference_pct = (
        reference_counts / len(reference)
    ).clip(lower=epsilon)

    current_pct = (
        current_counts / len(current)
    ).clip(lower=epsilon)

    psi = (
        (current_pct - reference_pct)
        * np.log(current_pct / reference_pct)
    ).sum()

    return float(psi)


def main():

    with open(PARAMS_PATH, "r", encoding="utf-8-sig") as file:
        config = yaml.safe_load(file)

    train = pd.read_csv(TRAIN_PATH)
    later = pd.read_csv(LATER_PATH)

    # Apply the same cleaning rules to both datasets.
    train = clean_data(train, config["cleaning"])
    later = clean_data(later, config["cleaning"])

    print("Cleaned training rows:", len(train))
    print("Cleaned later rows:", len(later))

    print("\nPopulation Stability Index (10 quantile bins)")
    print("-" * 55)

    psi_results = {}

    for feature in NUMERIC_FEATURES:

        psi = calculate_psi(
            train[feature],
            later[feature],
            bins=10
        )

        psi_results[feature] = psi

        print(f"{feature:20s}: {psi:.6f}")

    most_drifted = max(psi_results, key=psi_results.get)

    print("\nMost drifted feature:", most_drifted)
    print("Highest PSI:", f"{psi_results[most_drifted]:.6f}")

    return psi_results


if __name__ == "__main__":
    main()
