"""
Plot the dataset and the regression line of the trained model.

Shows the cars as points (mileage, price), the error of each car as a
vertical segment to the line, the line estimated by the model with its
formula in the legend, a ± RMSE band around it, and the thetas and
metrics in a box. The figure is saved to a PNG file and displayed when
a screen is available.
"""


###############################################################################
#                                   IMPORTS                                   #
###############################################################################

import argparse

import matplotlib.pyplot as plt
import pandas as pd

import shared


###############################################################################
#                                    MAIN                                     #
###############################################################################

if __name__ == "__main__":

    ########################## ARGUMENTS ###########################

    parser = argparse.ArgumentParser()
    parser.add_argument("--file", "-f", required=True)
    parser.add_argument("--model", "-m", default=shared.DEFAULT_MODEL_PATH)
    parser.add_argument("--output", "-o", default="output.png")

    args = parser.parse_args()

    ########################### METRICS ############################

    dataset, theta0, theta1 = shared.load_dataset_and_model_or_exit(
        args.file, args.model)
    mileages = dataset["km"]
    prices = dataset["price"]

    errors = shared.compute_errors(theta0, theta1, mileages, prices)
    mae = shared.compute_mae(errors)
    rmse = shared.compute_rmse(errors)
    r2 = shared.compute_r2(errors, prices)

    ############################ ERRORS ############################

    plt.style.use("seaborn-v0_8")
    fig, ax = plt.subplots()

    estimated_prices = shared.estimate_prices(theta0, theta1, mileages)
    ax.vlines(mileages, prices, estimated_prices,
              color="gray", alpha=0.6, linewidth=1, label="errors")
    ax.scatter(mileages, prices, label="dataset", zorder=3)

    ####################### REGRESSION LINE ########################

    line_mileages = pd.Series([0.0, mileages.max()])
    line_prices = shared.estimate_prices(theta0, theta1, line_mileages)

    sign = "-" if theta1 < 0 else "+"
    formula = f"price = {theta0:.2f} {sign} {abs(theta1):.5f} × km"
    ax.plot(line_mileages, line_prices,
            color="red", linewidth=2, label=formula)
    ax.fill_between(line_mileages, line_prices - rmse, line_prices + rmse,
                    color="red", alpha=0.15, label=f"± RMSE ({rmse:.0f} €)")
    ax.legend(loc="lower left")

    ########################### INFO BOX ###########################

    info_text = "\n".join([
        rf"$\theta_0$ = {theta0:.2f}",
        rf"$\theta_1$ = {theta1:.6f}",
        f"R² = {r2:.2f}",
        f"MAE = {mae:.2f} €",
        f"RMSE = {rmse:.2f} €",
    ])
    ax.text(0.97, 0.97, info_text, transform=ax.transAxes,
            ha="right", va="top",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

    ############################ OUTPUT ############################

    ax.set_title("Linear Regression")
    ax.set_xlabel("Mileage (km)", fontsize=12)
    ax.set_ylabel("Price (€)", fontsize=12)
    fig.savefig(args.output, dpi=300, bbox_inches="tight")
    plt.show()
