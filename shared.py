"""Code shared by the training and prediction programs.

Holds the hypothesis and the model file format, so that both programs
always agree on how a price is estimated and how thetas are stored.
"""

import json
import math
import sys
from typing import TypeGuard

import numpy as np
import pandas as pd
from pandas.errors import EmptyDataError


DEFAULT_MODEL_PATH = "model.json"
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


def estimate_price(theta0: float, theta1: float, mileage: float) -> float:
    """Return the estimated price for a mileage.

    Hypothesis imposed by the subject: theta0 + theta1 * mileage.
    """
    return theta0 + theta1 * mileage


def save_model(theta0: float, theta1: float,
               path: str = DEFAULT_MODEL_PATH) -> None:
    """Write theta0 and theta1 to a JSON file."""
    with open(path, "w") as f:
        json.dump({"theta0": theta0, "theta1": theta1}, f, indent=4)


def _is_valid_number(value: object) -> TypeGuard[float]:
    """Return True if value is a finite int or float (bool excluded)."""
    return (isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value))


def load_model(path: str = DEFAULT_MODEL_PATH) -> tuple[float, float]:
    """Return (theta0, theta1) read from a JSON model file.

    Falls back to (0, 0) if the file is missing (model not trained yet),
    or with a warning on stderr if the file is unreadable or invalid.
    """
    try:
        with open(path) as f:
            data = json.load(f)
    except FileNotFoundError:
        return 0.0, 0.0
    except (OSError, json.JSONDecodeError) as e:
        print(f"Warning: cannot read model '{path}' ({e}), using 0, 0.",
              file=sys.stderr)
        return 0.0, 0.0

    if not isinstance(data, dict):
        print(f"Warning: invalid model '{path}', using 0, 0.", file=sys.stderr)
        return 0.0, 0.0

    theta0 = data.get("theta0")
    theta1 = data.get("theta1")
    if not (_is_valid_number(theta0) and _is_valid_number(theta1)):
        print(f"Warning: missing or invalid thetas in '{path}', using 0, 0.",
              file=sys.stderr)
        return 0.0, 0.0

    return float(theta0), float(theta1)
