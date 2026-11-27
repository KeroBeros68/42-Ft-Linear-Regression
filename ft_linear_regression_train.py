"""Train a linear regression (price from mileage) with gradient descent.

Reads a CSV dataset with 'km' and 'price' columns, trains on normalised
data, converts the thetas back to the real scale and saves them for the
prediction program.
"""

import math
import argparse
import sys

import numpy as np
import pandas as pd
from pandas.errors import EmptyDataError

import shared

LEARNING_RATE = 0.1
TRAIN_EPOCH = 1000
REQUIRED_COLUMNS = ["km", "price"]


def _csv_lines(rows: pd.Series) -> str:
    """Format DataFrame indexes as CSV line numbers (line 1 is the header)."""
    lines = [str(i + 2) for i in rows.index[rows]]
    shown = ", ".join(lines[:5])
    return shown + (", ..." if len(lines) > 5 else "")


def load_dataset(path: str) -> pd.DataFrame:
    """Read the CSV and guarantee a dataset usable for training.

    Raises OSError if the file cannot be opened,
    ValueError if its content is not usable.
    """
    try:
        df = pd.read_csv(path, sep=",")
    except EmptyDataError:
        raise ValueError("dataset is empty")

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"missing column(s): {', '.join(missing)}")
    df = df[REQUIRED_COLUMNS]

    if df.empty:
        raise ValueError("dataset has a header but no data rows")

    for col in REQUIRED_COLUMNS:
        empty = df[col].isna()
        if empty.any():
            raise ValueError(
                f"column '{col}' has empty values (line {_csv_lines(empty)})")

        numeric = pd.to_numeric(df[col], errors="coerce")
        invalid = numeric.isna() | ~np.isfinite(numeric.fillna(0))
        if invalid.any():
            raise ValueError(
                f"column '{col}' has non-numeric values "
                f"(line {_csv_lines(invalid)})")
        df[col] = numeric.astype(float)

        negative = df[col] < 0
        if negative.any():
            raise ValueError(
                f"column '{col}' has negative values "
                f"(line {_csv_lines(negative)})")

    if len(df) < 2:
        raise ValueError("at least 2 data rows are required")

    for col in REQUIRED_COLUMNS:
        if not df[col].std() > 0:
            raise ValueError(f"all values in column '{col}' are identical")

    return df


def normalise(column: pd.Series) -> pd.Series:
    """Standardise a column: (value - mean) / standard deviation."""
    return (column - column.mean()) / column.std()


def train(epoch: int, km_normalised: pd.Series, price_normalised: pd.Series,
          learning_rate: float) -> tuple[float, float]:
    """Run gradient descent and return the learned (theta0, theta1).

    Uses the formulas imposed by the subject, with a simultaneous update
    of both thetas. Inputs must be normalised, so the returned thetas are
    on the normalised scale (see denormalise_thetas).
    """
    m = len(km_normalised)
    theta0 = 0.0
    theta1 = 0.0
    for _ in range(epoch):
        sum_errors = 0.0
        sum_errors_times_km = 0.0
        for km, price in zip(km_normalised, price_normalised):
            estimated_price = shared.estimate_price(theta0, theta1, km)
            sum_errors += estimated_price - price
            sum_errors_times_km += (estimated_price - price) * km

        theta0 = theta0 - learning_rate * sum_errors / m
        theta1 = theta1 - learning_rate * sum_errors_times_km / m

    return theta0, theta1


def denormalise_thetas(theta0: float, theta1: float,
                       km: pd.Series, price: pd.Series) -> tuple[float, float]:
    """Convert thetas learned on normalised data to the real scale.

    km and price must be the REAL (non-normalised) columns.
    """
    def real_price(mileage: float) -> float:
        """Predict a real price from a real mileage (normalised model)."""
        km_prime = (mileage - km.mean()) / km.std()
        price_prime = shared.estimate_price(theta0, theta1, km_prime)
        return price_prime * price.std() + price.mean()

    real_theta0 = real_price(0)
    real_theta1 = real_price(1) - real_theta0
    return real_theta0, real_theta1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rate", "-r", type=float, default=LEARNING_RATE)
    parser.add_argument("--epoch", "-e", type=int, default=TRAIN_EPOCH)
    parser.add_argument("--output", "-o", default=shared.DEFAULT_MODEL_PATH)
    parser.add_argument("--file", "-f", required=True)

    args = parser.parse_args()

    if args.epoch <= 0:
        print(f"Error: epoch must be a positive integer (got {args.epoch}).",
              file=sys.stderr)
        sys.exit(1)

    if not (math.isfinite(args.rate) and args.rate > 0):
        print(f"Error: rate must be a positive number (got {args.rate}).",
              file=sys.stderr)
        sys.exit(1)

    try:
        df = load_dataset(args.file)
    except OSError as e:
        print(f"Error: cannot read dataset '{args.file}': {e.strerror}.",
              file=sys.stderr)
        sys.exit(1)
    except ValueError as e:
        print(f"Error: invalid dataset '{args.file}': {e}.", file=sys.stderr)
        sys.exit(1)

    theta0_normalised, theta1_normalised = train(
        args.epoch,
        normalise(df["km"]),
        normalise(df["price"]),
        args.rate,
    )

    theta0, theta1 = denormalise_thetas(
        theta0_normalised, theta1_normalised, df["km"], df["price"]
    )

    if not (math.isfinite(theta0) and math.isfinite(theta1)):
        print("Error: training diverged (non-finite thetas), "
              "try a smaller rate. Model not saved.", file=sys.stderr)
        sys.exit(1)

    print(f"theta0 = {theta0}")
    print(f"theta1 = {theta1}")

    shared.save_model(theta0, theta1, args.output)
