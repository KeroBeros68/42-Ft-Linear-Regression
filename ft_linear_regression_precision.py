"""Measure the precision of the trained model on a dataset.

Compares the prices estimated by the model with the real prices and
prints three metrics:
- MAE: mean absolute error, the average gap between estimate and price.
- RMSE: root mean squared error, like MAE but penalises big errors more.
- R²: share of the price variation explained by the mileage
  (1 = perfect, 0 = no better than always predicting the mean price,
  negative = worse than that).
"""

from math import sqrt
import sys
import argparse

import shared

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", "-f", required=True)
    parser.add_argument("--model", "-m", default=shared.DEFAULT_MODEL_PATH)

    args = parser.parse_args()

    try:
        df = shared.load_dataset(args.file)
    except OSError as e:
        print(f"Error: cannot read dataset '{args.file}': {e.strerror}.",
              file=sys.stderr)
        sys.exit(1)
    except ValueError as e:
        print(f"Error: invalid dataset '{args.file}': {e}.", file=sys.stderr)
        sys.exit(1)

    theta0, theta1 = shared.load_model(args.model)
    if theta0 == 0 and theta1 == 0:
        print(f"Warning: no trained model found in '{args.model}' "
              "(theta0 = theta1 = 0), run the training program first.",
              file=sys.stderr)

    df["estimated_price"] = [shared.estimate_price(theta0, theta1, x)
                             for x in df["km"]]

    errors = df["price"] - df["estimated_price"]
    mae = errors.abs().mean()
    rmse = sqrt((errors ** 2).mean())

    ss_res = (errors ** 2).sum()
    ss_tot = ((df["price"] - df["price"].mean()) ** 2).sum()
    r2 = 1 - (ss_res / ss_tot)

    print(f"Model precision on '{args.file}' ({len(df)} cars):")
    print(f"  MAE  : {mae:.2f} € (average error)")
    print(f"  RMSE : {rmse:.2f} € (penalises big errors)")
    if r2 >= 0:
        meaning = f"{r2:.0%} of the price variation explained by the mileage"
    else:
        meaning = "worse than always predicting the mean price"
    print(f"  R²   : {r2:.2f} ({meaning})")
