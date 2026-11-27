"""Code shared by the training and prediction programs.

Holds the hypothesis and the model file format, so that both programs
always agree on how a price is estimated and how thetas are stored.
"""

import json
import math
import sys
from typing import TypeGuard


DEFAULT_MODEL_PATH = "model.json"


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
