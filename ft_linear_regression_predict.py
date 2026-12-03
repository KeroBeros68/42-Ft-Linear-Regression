"""
Predict the price of a car for a mileage entered by the user.

Uses the thetas saved by the training program, or 0 and 0 if the model
has not been trained yet.
"""


###############################################################################
#                                   IMPORTS                                   #
###############################################################################

import math
import argparse

import shared


###############################################################################
#                                 USER INPUT                                  #
###############################################################################

def prompt_mileage() -> float:
    """
    Asks the user for a mileage until a valid one is given.

    Raises EOFError or KeyboardInterrupt if the user stops typing
    (Ctrl+D or Ctrl+C).

    @return  a finite, positive mileage
    """
    while True:
        raw = input("Enter a mileage (km): ").strip()
        try:
            mileage = float(raw)
        except ValueError:
            print(f"'{raw}' is not a number, try again.")
            continue
        if not math.isfinite(mileage):
            print("Mileage must be a finite number, try again.")
            continue
        if mileage < 0:
            print("Mileage cannot be negative, try again.")
            continue
        return mileage


###############################################################################
#                                    MAIN                                     #
###############################################################################

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", "-m", default=shared.DEFAULT_MODEL_PATH)

    args = parser.parse_args()

    theta0, theta1 = shared.load_model(args.model)

    try:
        mileage = prompt_mileage()
    except (EOFError, KeyboardInterrupt):
        print("\nAborted.")
        raise SystemExit(1)

    price = shared.estimate_price(theta0, theta1, mileage)
    print(f"{price:.2f}")
