"""
Measure the precision of the trained model on a dataset.

Compares the prices estimated by the model with the real prices and
prints three metrics:
- MAE: mean absolute error, the average gap between estimate and price.
- RMSE: root mean squared error, like MAE but penalises big errors more.
- R²: share of the price variation explained by the mileage
  (1 = perfect, 0 = no better than always predicting the mean price,
  negative = worse than that).
"""


###############################################################################
#                                   IMPORTS                                   #
###############################################################################

import argparse

import shared


###############################################################################
#                                    MAIN                                     #
###############################################################################

if __name__ == "__main__":

    ########################## ARGUMENTS ###########################

    parser = argparse.ArgumentParser()
    parser.add_argument("--file", "-f", required=True)
    parser.add_argument("--model", "-m", default=shared.DEFAULT_MODEL_PATH)

    args = parser.parse_args()

    ########################### METRICS ############################

    dataset, theta0, theta1 = shared.load_dataset_and_model_or_exit(
        args.file, args.model)

    errors = shared.compute_errors(theta0, theta1, dataset["km"],
                                   dataset["price"])
    mae = shared.compute_mae(errors)
    rmse = shared.compute_rmse(errors)
    r2 = shared.compute_r2(errors, dataset["price"])

    ############################ REPORT ############################

    print(f"Model precision on '{args.file}' ({len(dataset)} cars):")
    print(f"  MAE  : {mae:.2f} € (average error)")
    print(f"  RMSE : {rmse:.2f} € (penalises big errors)")
    if r2 >= 0:
        meaning = f"{r2:.0%} of the price variation explained by the mileage"
    else:
        meaning = "worse than always predicting the mean price"
    print(f"  R²   : {r2:.2f} ({meaning})")
