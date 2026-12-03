"""
Train a linear regression (price from mileage) with gradient descent.

Reads a CSV dataset with 'km' and 'price' columns, trains on normalised
data, converts the thetas back to the real scale and saves them for the
prediction program.
"""


###############################################################################
#                                   IMPORTS                                   #
###############################################################################

import math
import argparse
import sys

import pandas as pd

import shared


###############################################################################
#                                  CONSTANTS                                  #
###############################################################################

DEFAULT_LEARNING_RATE = 0.1
DEFAULT_EPOCHS = 1000


###############################################################################
#                                NORMALISATION                                #
###############################################################################

def normalise(column: pd.Series) -> pd.Series:
    """
    Standardises a column: (value - mean) / standard deviation.

    @param column  the values to standardise
    @return        the values with mean 0 and standard deviation 1
    """
    return (column - column.mean()) / column.std()


def denormalise_thetas(theta0: float, theta1: float,
                       mileages: pd.Series,
                       prices: pd.Series) -> tuple[float, float]:
    """
    Converts thetas learned on normalised data to the real scale.

    mileages and prices must be the REAL (non-normalised) columns.

    @param theta0    intercept learned on normalised data
    @param theta1    slope learned on normalised data
    @param mileages  the real mileages
    @param prices    the real prices
    @return          (theta0, theta1) on the real scale
    """
    def real_price(mileage: float) -> float:
        """
        Predicts a real price from a real mileage (normalised model).

        @param mileage  a real mileage, in km
        @return         the estimated real price
        """
        mileage_normalised = (mileage - mileages.mean()) / mileages.std()
        price_normalised = shared.estimate_price(theta0, theta1,
                                                 mileage_normalised)
        return price_normalised * prices.std() + prices.mean()

    real_theta0 = real_price(0)
    real_theta1 = real_price(1) - real_theta0
    return real_theta0, real_theta1


###############################################################################
#                              GRADIENT DESCENT                               #
###############################################################################

def train(mileages: pd.Series, prices: pd.Series,
          learning_rate: float, epochs: int) -> tuple[float, float]:
    """
    Runs gradient descent and returns the learned thetas.

    Uses the formulas imposed by the subject, with a simultaneous update
    of both thetas. Inputs must be normalised, so the returned thetas are
    on the normalised scale (see denormalise_thetas).

    With a suitable learning rate, the cost goes down at every epoch.
    Raises ArithmeticError as soon as it rises above its initial value,
    which means the learning rate is too high and the training diverges.

    @param mileages       the normalised mileages
    @param prices         the normalised prices
    @param learning_rate  the length of each step
    @param epochs         the number of steps
    @return               (theta0, theta1) on the normalised scale
    """
    m = len(mileages)  # number of examples, named as in the subject
    theta0 = 0.0
    theta1 = 0.0

    # RMSE is used as the cost: it grows and shrinks with J
    initial_rmse = shared.compute_rmse(
        shared.compute_errors(theta0, theta1, mileages, prices))

    for epoch in range(1, epochs + 1):
        sum_errors = 0.0
        sum_errors_times_mileage = 0.0
        for mileage, price in zip(mileages, prices):
            error = shared.estimate_price(theta0, theta1, mileage) - price
            sum_errors += error
            sum_errors_times_mileage += error * mileage

        tmp_theta0 = learning_rate * sum_errors / m
        tmp_theta1 = learning_rate * sum_errors_times_mileage / m
        theta0 -= tmp_theta0
        theta1 -= tmp_theta1

        current_rmse = shared.compute_rmse(
            shared.compute_errors(theta0, theta1, mileages, prices))
        if not current_rmse <= initial_rmse:  # also catches NaN
            raise ArithmeticError(
                f"training diverged at epoch {epoch} (cost increased)")

    return theta0, theta1


###############################################################################
#                                    MAIN                                     #
###############################################################################

if __name__ == "__main__":

    ########################## ARGUMENTS ###########################

    parser = argparse.ArgumentParser()
    parser.add_argument("--rate", "-r", type=float,
                        default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--epoch", "-e", type=int, default=DEFAULT_EPOCHS)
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

    ########################### TRAINING ###########################

    dataset = shared.load_dataset_or_exit(args.file)

    try:
        theta0_normalised, theta1_normalised = train(
            normalise(dataset["km"]),
            normalise(dataset["price"]),
            args.rate,
            args.epoch,
        )
    except ArithmeticError as e:
        print(f"Error: {e}, try a smaller rate. Model not saved.",
              file=sys.stderr)
        sys.exit(1)

    theta0, theta1 = denormalise_thetas(
        theta0_normalised, theta1_normalised,
        dataset["km"], dataset["price"],
    )

    ############################# SAVE #############################

    # Safety net: should not happen once train has checked the cost
    if not (math.isfinite(theta0) and math.isfinite(theta1)):
        print("Error: non-finite thetas after training. Model not saved.",
              file=sys.stderr)
        sys.exit(1)

    print(f"theta0 = {theta0}")
    print(f"theta1 = {theta1}")

    shared.save_model(theta0, theta1, args.output)
