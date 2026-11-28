"""Code shared by the train, predict, precision and graph programs.

Holds the hypothesis, the precision metrics, the dataset validation and
the model file format, so that every program agrees on how a price is
estimated and measured, which data is valid and how thetas are stored.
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


# --- Hypothesis --------------------------------------------------------------

def estimate_price(theta0: float, theta1: float, mileage: float) -> float:
    """Return the estimated price for a mileage.

    Hypothesis imposed by the subject: theta0 + theta1 * mileage.
    """
    return theta0 + theta1 * mileage


def estimate_prices(theta0: float, theta1: float,
                    mileages: pd.Series) -> pd.Series:
    """Apply estimate_price to every mileage of a column."""
    return mileages.map(lambda km: estimate_price(theta0, theta1, km))


# --- Metrics -----------------------------------------------------------------

def compute_errors(theta0: float, theta1: float,
                   mileages: pd.Series, prices: pd.Series) -> pd.Series:
    """Return the error of each car: estimated price - real price.

    Same sign convention as the training program.
    """
    return estimate_prices(theta0, theta1, mileages) - prices


def compute_mae(errors: pd.Series) -> float:
    """Return the mean absolute error."""
    return float(errors.abs().mean())


def compute_rmse(errors: pd.Series) -> float:
    """Return the root mean squared error."""
    return math.sqrt((errors ** 2).mean())


def compute_r2(errors: pd.Series, prices: pd.Series) -> float:
    """Return the coefficient of determination R².

    Compares the model errors with those of a naive model that always
    predicts the mean of the real prices.
    """
    ss_res = (errors ** 2).sum()
    ss_tot = ((prices - prices.mean()) ** 2).sum()
    return float(1 - ss_res / ss_tot)


# --- Dataset -----------------------------------------------------------------


def _format_csv_lines(mask: pd.Series) -> str:
    """Format the rows selected by mask as CSV line numbers.

    Line 1 of the file is the header, and pandas counts rows from 0,
    so row i is on line i + 2. Only the first 5 lines are listed.
    """
    lines = [str(row + 2) for row in mask.index[mask]]
    shown = ", ".join(lines[:5])
    return shown + (", ..." if len(lines) > 5 else "")


def load_dataset(path: str) -> pd.DataFrame:
    """Read the CSV and guarantee a dataset usable for training.

    Raises OSError if the file cannot be opened,
    ValueError if its content is not usable.
    """
    try:
        dataset = pd.read_csv(path, sep=",")
    except EmptyDataError:
        raise ValueError("dataset is empty")

    missing = [col for col in REQUIRED_COLUMNS if col not in dataset.columns]
    if missing:
        raise ValueError(f"missing column(s): {', '.join(missing)}")
    dataset = dataset[REQUIRED_COLUMNS]

    if dataset.empty:
        raise ValueError("dataset has a header but no data rows")

    for column in REQUIRED_COLUMNS:
        is_empty = dataset[column].isna()
        if is_empty.any():
            raise ValueError(
                f"column '{column}' has empty values "
                f"(line {_format_csv_lines(is_empty)})")

        numbers = pd.to_numeric(dataset[column], errors="coerce")
        is_invalid = numbers.isna() | ~np.isfinite(numbers.fillna(0))
        if is_invalid.any():
            raise ValueError(
                f"column '{column}' has non-numeric values "
                f"(line {_format_csv_lines(is_invalid)})")
        dataset[column] = numbers.astype(float)

        is_negative = dataset[column] < 0
        if is_negative.any():
            raise ValueError(
                f"column '{column}' has negative values "
                f"(line {_format_csv_lines(is_negative)})")

    if len(dataset) < 2:
        raise ValueError("at least 2 data rows are required")

    for column in REQUIRED_COLUMNS:
        if not dataset[column].std() > 0:
            raise ValueError(f"all values in column '{column}' are identical")

    return dataset


def load_dataset_or_exit(path: str) -> pd.DataFrame:
    """Return the dataset, or print the error and exit the program.

    Meant for the command line programs only.
    """
    try:
        return load_dataset(path)
    except OSError as e:
        print(f"Error: cannot read dataset '{path}': {e.strerror}.",
              file=sys.stderr)
    except ValueError as e:
        print(f"Error: invalid dataset '{path}': {e}.", file=sys.stderr)
    sys.exit(1)


# --- Model -------------------------------------------------------------------

def save_model(theta0: float, theta1: float,
               path: str = DEFAULT_MODEL_PATH) -> None:
    """Write theta0 and theta1 to a JSON file."""
    with open(path, "w") as f:
        json.dump({"theta0": theta0, "theta1": theta1}, f, indent=4)


def _is_valid_number(value: object) -> TypeGuard[float]:
    """Return True if value is a finite int or float (bool excluded)."""
    # bool is a subclass of int in Python: exclude it explicitly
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
            content = json.load(f)
    except FileNotFoundError:
        return 0.0, 0.0
    except (OSError, json.JSONDecodeError) as e:
        print(f"Warning: cannot read model '{path}' ({e}), using 0, 0.",
              file=sys.stderr)
        return 0.0, 0.0

    if not isinstance(content, dict):
        print(f"Warning: invalid model '{path}', using 0, 0.", file=sys.stderr)
        return 0.0, 0.0

    theta0 = content.get("theta0")
    theta1 = content.get("theta1")
    if not (_is_valid_number(theta0) and _is_valid_number(theta1)):
        print(f"Warning: missing or invalid thetas in '{path}', using 0, 0.",
              file=sys.stderr)
        return 0.0, 0.0

    return float(theta0), float(theta1)


def load_dataset_and_model_or_exit(
        dataset_path: str,
        model_path: str) -> tuple[pd.DataFrame, float, float]:
    """Return (dataset, theta0, theta1) for the evaluation programs.

    Exits if the dataset is invalid. Warns on stderr if the model is not
    trained yet (both thetas at 0).
    """
    dataset = load_dataset_or_exit(dataset_path)

    theta0, theta1 = load_model(model_path)
    if theta0 == 0 and theta1 == 0:
        print(f"Warning: no trained model found in '{model_path}' "
              "(theta0 = theta1 = 0), run the training program first.",
              file=sys.stderr)

    return dataset, theta0, theta1
