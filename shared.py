"""
Code shared by the train, predict, precision and graph programs.

Holds the hypothesis, the precision metrics, the dataset validation and
the model file format, so that every program agrees on how a price is
estimated and measured, which data is valid and how thetas are stored.
"""


###############################################################################
#                                   IMPORTS                                   #
###############################################################################

import json
import math
import sys
from typing import TypeGuard

import numpy as np
import pandas as pd
from pandas.errors import EmptyDataError


###############################################################################
#                                  CONSTANTS                                  #
###############################################################################

DEFAULT_MODEL_PATH = "model.json"
REQUIRED_COLUMNS = ["km", "price"]


###############################################################################
#                                 HYPOTHESIS                                  #
###############################################################################

def estimate_price(theta0: float, theta1: float, mileage: float) -> float:
    """
    Returns the estimated price for a mileage.

    Hypothesis imposed by the subject: theta0 + theta1 * mileage.

    @param theta0   intercept: the estimated price at 0 km
    @param theta1   slope: the price change for each extra km
    @param mileage  the mileage of the car, in km
    @return         the estimated price
    """
    return theta0 + theta1 * mileage


def estimate_prices(theta0: float, theta1: float,
                    mileages: pd.Series) -> pd.Series:
    """
    Applies estimate_price to every mileage of a column.

    @param theta0    intercept of the model
    @param theta1    slope of the model
    @param mileages  the mileages, in km
    @return          the estimated prices, with the same index
    """
    return mileages.map(lambda km: estimate_price(theta0, theta1, km))


###############################################################################
#                                   METRICS                                   #
###############################################################################

def compute_errors(theta0: float, theta1: float,
                   mileages: pd.Series, prices: pd.Series) -> pd.Series:
    """
    Returns the error of each car: estimated price - real price.

    Same sign convention as the training program.

    @param theta0    intercept of the model
    @param theta1    slope of the model
    @param mileages  the mileages, in km
    @param prices    the real prices
    @return          the error of each car
    """
    return estimate_prices(theta0, theta1, mileages) - prices


def compute_mae(errors: pd.Series) -> float:
    """
    Returns the mean absolute error.

    @param errors  the error of each car (see compute_errors)
    @return        the average gap between estimate and real price
    """
    return float(errors.abs().mean())


def compute_rmse(errors: pd.Series) -> float:
    """
    Returns the root mean squared error.

    @param errors  the error of each car (see compute_errors)
    @return        like the MAE, but big errors weigh more
    """
    return math.sqrt((errors ** 2).mean())


def compute_r2(errors: pd.Series, prices: pd.Series) -> float:
    """
    Returns the coefficient of determination R².

    Compares the model errors with those of a naive model that always
    predicts the mean of the real prices.

    @param errors  the error of each car (see compute_errors)
    @param prices  the real prices
    @return        1 for a perfect model, 0 for no better than the mean,
                   negative for worse than that
    """
    ss_res = (errors ** 2).sum()
    ss_tot = ((prices - prices.mean()) ** 2).sum()
    return float(1 - ss_res / ss_tot)


###############################################################################
#                                   DATASET                                   #
###############################################################################

def _format_csv_lines(mask: pd.Series) -> str:
    """
    Formats the rows selected by mask as CSV line numbers.

    Line 1 of the file is the header, and pandas counts rows from 0,
    so row i is on line i + 2. Only the first 5 lines are listed.

    @param mask  True for each row to list
    @return      the line numbers, comma separated
    """
    lines = [str(row + 2) for row in mask.index[mask]]
    shown = ", ".join(lines[:5])
    return shown + (", ..." if len(lines) > 5 else "")


def load_dataset(path: str) -> pd.DataFrame:
    """
    Reads the CSV and guarantees a dataset usable for training.

    Raises OSError if the file cannot be opened, ValueError if its
    content is not usable.

    @param path  path of the CSV file
    @return      the km and price columns, as floats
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
    """
    Returns the dataset, or prints the error and exits the program.

    Meant for the command line programs only.

    @param path  path of the CSV file
    @return      the validated dataset
    """
    try:
        return load_dataset(path)
    except OSError as e:
        print(f"Error: cannot read dataset '{path}': {e.strerror}.",
              file=sys.stderr)
    except ValueError as e:
        print(f"Error: invalid dataset '{path}': {e}.", file=sys.stderr)
    sys.exit(1)


###############################################################################
#                                    MODEL                                    #
###############################################################################

def save_model(theta0: float, theta1: float,
               path: str = DEFAULT_MODEL_PATH) -> None:
    """
    Writes theta0 and theta1 to a JSON file.

    @param theta0  intercept of the model
    @param theta1  slope of the model
    @param path    path of the JSON file
    """
    with open(path, "w") as f:
        json.dump({"theta0": theta0, "theta1": theta1}, f, indent=4)


def _is_valid_number(value: object) -> TypeGuard[float]:
    """Returns True if value is a finite int or float (bool excluded)."""
    # bool is a subclass of int in Python: exclude it explicitly
    return (isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value))


def load_model(path: str = DEFAULT_MODEL_PATH) -> tuple[float, float]:
    """
    Returns the thetas read from a JSON model file.

    Falls back to (0, 0) if the file is missing (model not trained yet),
    or with a warning on stderr if the file is unreadable or invalid.

    @param path  path of the JSON file
    @return      (theta0, theta1)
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
    """
    Returns the dataset and the thetas for the evaluation programs.

    Exits if the dataset is invalid. Warns on stderr if the model is not
    trained yet (both thetas at 0).

    @param dataset_path  path of the CSV file
    @param model_path    path of the JSON model file
    @return              (dataset, theta0, theta1)
    """
    dataset = load_dataset_or_exit(dataset_path)

    theta0, theta1 = load_model(model_path)
    if theta0 == 0 and theta1 == 0:
        print(f"Warning: no trained model found in '{model_path}' "
              "(theta0 = theta1 = 0), run the training program first.",
              file=sys.stderr)

    return dataset, theta0, theta1
