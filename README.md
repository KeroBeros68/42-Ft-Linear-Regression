*This project has been created as part of the 42 curriculum by kebertra.*

# 📈 ft_linear_regression

## 📝 Description

ft_linear_regression is an introduction to machine learning: it predicts the
price of a car from its mileage with a **linear regression** trained by
**gradient descent**, written from scratch (no `numpy.polyfit`, no
scikit-learn).

The model is the hypothesis imposed by the subject:

```
estimatePrice(mileage) = θ0 + θ1 × mileage
```

The project is made of two mandatory programs and two bonus programs:

| Program | Role |
|---|---|
| `ft_linear_regression_train.py` | Reads the dataset, runs gradient descent and saves θ0 and θ1 |
| `ft_linear_regression_predict.py` | Asks for a mileage and prints the estimated price |
| `ft_linear_regression_precision.py` | **Bonus**: measures the precision of the model (MAE, RMSE, R²) |
| `ft_linear_regression_graph.py` | **Bonus**: plots the data, the regression line and the errors |

Before any training, θ0 and θ1 are both 0, so the prediction program
returns 0 until the training program has been run.

## 📐 Theory

### 🎯 Linear regression

A **regression** predicts a number (here, a price) from one or more known
values (here, the mileage). A **linear** regression assumes that the
relation is a straight line:

$$
h_\theta(x) = \theta_0 + \theta_1 x
$$

- $x$ is the input (the mileage), $h_\theta(x)$ the estimated price;
- $\theta_0$ is the **intercept**: the estimated price at 0 km;
- $\theta_1$ is the **slope**: how much the price changes for each extra km
  (negative here, since a car loses value as it drives).

The dataset gives $m$ examples $(x_i, y_i)$: a mileage and the real price.
Learning means finding the $\theta_0$ and $\theta_1$ of the line that fits
these points best.

### 📉 The cost function

To compare two lines, we need a number that says how wrong a line is. For
each car, the **error** (or residual) is the gap between the estimate and the
real price: $h_\theta(x_i) - y_i$. The cost is the mean of the squared
errors:

$$
J(\theta_0, \theta_1) = \frac{1}{2m} \sum_{i=1}^{m} \left( h_\theta(x_i) - y_i \right)^2
$$

- Errors are **squared** so that errors above and below the line do not
  cancel out, and so that big errors weigh more than small ones.
- The $\frac{1}{2}$ is only there to simplify the derivative below.
- This is the **least squares** method: the best line is the one with the
  smallest $J$. On the graph, it is the line that makes the grey segments
  as short as possible.

For a linear regression, $J$ is a **convex** bowl: it has a single minimum
and no trap (local minimum). Any path that keeps going down reaches the best
line.

### ⛰️ Gradient descent

Imagine standing somewhere on the bowl $J$ in the fog. You cannot see the
bottom, but you can feel the slope under your feet. Gradient descent takes a
step **downhill**, feels the slope again, and repeats.

The slope is given by the **partial derivatives** of $J$, one per theta:

$$
\frac{\partial J}{\partial \theta_0} = \frac{1}{m} \sum_{i=1}^{m} \left( h_\theta(x_i) - y_i \right)
\qquad
\frac{\partial J}{\partial \theta_1} = \frac{1}{m} \sum_{i=1}^{m} \left( h_\theta(x_i) - y_i \right) x_i
$$

- For $\theta_0$: the mean error. If the line is on average too high, the
  mean error is positive, and $\theta_0$ must go down.
- For $\theta_1$: each error weighted by its mileage. Errors on cars with a
  high mileage pull harder on the slope.

Each step moves the thetas against the slope, scaled by the **learning
rate** $\alpha$:

$$
\theta_0 \leftarrow \theta_0 - \alpha \frac{\partial J}{\partial \theta_0}
\qquad
\theta_1 \leftarrow \theta_1 - \alpha \frac{\partial J}{\partial \theta_1}
$$

These are exactly the `tmpθ0` and `tmpθ1` formulas of the subject.

- **Simultaneous update**: both derivatives are computed with the *same*
  old thetas, and only then are both thetas changed. Updating $\theta_0$
  first and then using it to compute $\theta_1$ would mix two different
  lines in one step.
- **Epochs**: one step uses the whole dataset (batch gradient descent). The
  number of epochs is the number of steps.

### 🎚️ The learning rate

$\alpha$ is the length of each step:

- **too small**: the descent is correct but slow, and stops before the
  bottom (with $\alpha = 0.001$ and 1000 epochs, $\theta_0$ only reaches
  7669 instead of 8500);
- **well chosen**: the thetas settle on the minimum (from $\alpha = 0.01$
  upwards, 1000 epochs give the same thetas to 4 digits);
- **too big**: each step jumps over the bottom to a higher point on the
  other side, and the thetas grow without limit. On standardised data, this
  happens above $\alpha = 2$.

### 📏 Why standardise

The shape of the bowl depends on the scale of the data. With raw mileages
(around 100 000), $\frac{\partial J}{\partial \theta_1}$ is about 100 000
times larger than $\frac{\partial J}{\partial \theta_0}$: the bowl is a
very narrow valley. One learning rate cannot suit both thetas: small enough
for $\theta_1$ means $\theta_0$ barely moves.

Standardising each column ($\frac{x - \mu}{\sigma}$, mean 0, standard
deviation 1) turns the valley into a round bowl, where the same step works
for both thetas. On standardised data, the minimum is also easy to read:
$\theta_0 = 0$ (the line goes through the mean point) and $\theta_1$ equals
the **correlation** between mileage and price ($-0.856$ here).

### ✏️ A worked example

Two cars: $(x, y) = (1, 3)$ and $(2, 5)$, with $\alpha = 0.1$ and the thetas
starting at 0.

1. Estimates: $h(1) = 0$ and $h(2) = 0$. Errors: $-3$ and $-5$.
2. $\frac{\partial J}{\partial \theta_0} = \frac{-3 - 5}{2} = -4$ and
   $\frac{\partial J}{\partial \theta_1} = \frac{-3 \times 1 - 5 \times 2}{2} = -6.5$.
3. $\theta_0 = 0 - 0.1 \times (-4) = 0.4$ and
   $\theta_1 = 0 - 0.1 \times (-6.5) = 0.65$.

After one step, the line $0.4 + 0.65x$ has moved toward the points. Repeated
steps bring it to the exact line through both points, $1 + 2x$.

### 🧮 Why not a direct formula?

For a straight line, the least squares minimum also has a direct formula:
$\theta_1 = \frac{\text{cov}(x, y)}{\text{var}(x)}$ and
$\theta_0 = \bar{y} - \theta_1 \bar{x}$. The subject asks for gradient
descent because it is the method that scales: it still works with many
inputs, or with models (like neural networks) where no direct formula
exists. Both methods give the same thetas here.

## 🏗️ Architecture

### 📁 Repository layout

```
.
├── data.csv                            # dataset: km,price (24 cars)
├── shared.py                           # code shared by the 4 programs
├── ft_linear_regression_train.py       # training (mandatory)
├── ft_linear_regression_predict.py     # prediction (mandatory)
├── ft_linear_regression_precision.py   # precision (bonus)
├── ft_linear_regression_graph.py       # graph (bonus)
├── assets/                             # graphs shown in this README
├── pyproject.toml / uv.lock            # dependencies (uv)
└── model.json                          # generated by training (git-ignored)
```

### 🧩 `shared.py`

Every program imports `shared.py`, so they all agree on the same rules:

- **Hypothesis**: `estimate_price` (one mileage) and `estimate_prices`
  (a whole column). Training, prediction, precision and the graph all use
  the same function.
- **Metrics**: `compute_errors`, `compute_mae`, `compute_rmse`, `compute_r2`.
- **Dataset**: `load_dataset` checks the CSV before anything is computed
  (see Input validation below).
- **Model**: `save_model` / `load_model` read and write `model.json`.
  A missing model gives `(0, 0)`, as the subject requires. An unreadable or
  invalid model also gives `(0, 0)`, with a warning.

### 💾 Model file

The two thetas are saved as JSON, which is enough for two numbers and is
readable by hand:

```json
{
    "theta0": 8499.599649933214,
    "theta1": -0.021448963590955827
}
```

## 🧠 How the training works

### 📏 Standardisation

Both columns are **standardised** before training (see Why standardise
above):

```
normalised = (value - mean) / standard deviation
```

Standardisation was chosen over min-max scaling because mileages and prices
have no fixed bounds. Both columns are normalised so that the data stays
consistent.

### 🔁 Gradient descent

Each epoch goes through the whole dataset and applies the formulas of the
subject (derived in Gradient descent above), with `m` the number of cars:

```
tmpθ0 = learningRate × (1/m) × Σ (estimatePrice(mileage[i]) - price[i])
tmpθ1 = learningRate × (1/m) × Σ (estimatePrice(mileage[i]) - price[i]) × mileage[i]
```

Both thetas are then updated **at the same time** (`θ -= tmpθ`): the errors
of an epoch are all computed with the thetas of the previous epoch.

### 🔄 Back to the real scale

The learned thetas work on normalised values. To save thetas that the
prediction program can use directly on real mileages, the training program
uses the normalised model to predict the real price at 0 km and at 1 km:

```
θ0 = real price at 0 km
θ1 = real price at 1 km - real price at 0 km
```

This works because the model is a straight line: its value at 0 gives the
intercept, and the difference over 1 km gives the slope.

### 🛡️ Input validation

- **Dataset**: missing file, empty file, missing `km` or `price` column,
  empty, non-numeric, infinite or negative values (with their CSV line
  numbers), fewer than 2 rows, or a column where all values are identical
  (its standard deviation would be 0). Each case stops the program with a
  clear message.
- **Arguments**: the learning rate must be a positive finite number, and the
  number of epochs a positive integer.
- **Divergence**: with a suitable learning rate, the cost goes down at every
  epoch. If it rises above its initial value, the learning rate is too high:
  the training stops at once and the model is **not saved**.
- **Prediction**: the mileage is asked again until it is a valid positive
  number. `Ctrl+D` / `Ctrl+C` exit cleanly.

## 🚀 Instructions

### ✅ Prerequisites

- Python 3.10 or newer.
- [`uv`](https://github.com/astral-sh/uv) for the dependencies (pandas,
  numpy, matplotlib).

### 📥 Installation

```bash
uv sync
```

### 🏋️ Training

```bash
uv run ft_linear_regression_train.py -f data.csv
```

```
theta0 = 8499.599649933214
theta1 = -0.021448963590955827
```

| Option | Default | Meaning |
|---|---|---|
| `--file`, `-f` | *(required)* | CSV dataset with `km` and `price` columns |
| `--rate`, `-r` | `0.1` | learning rate |
| `--epoch`, `-e` | `1000` | number of passes over the dataset |
| `--output`, `-o` | `model.json` | where to save the thetas |

### 🔮 Prediction

```bash
uv run ft_linear_regression_predict.py
```

```
Enter a mileage (km): 240000
3351.85
```

| Option | Default | Meaning |
|---|---|---|
| `--model`, `-m` | `model.json` | thetas to use (0 and 0 if the file is missing) |

### 🎯 Precision (bonus)

```bash
uv run ft_linear_regression_precision.py -f data.csv
```

```
Model precision on 'data.csv' (24 cars):
  MAE  : 557.84 € (average error)
  RMSE : 667.57 € (penalises big errors)
  R²   : 0.73 (73% of the price variation explained by the mileage)
```

- **MAE** (mean absolute error): on average, an estimate is ~558 € away from
  the real price.
- **RMSE** (root mean squared error): like the MAE, but big errors count
  more. It is higher than the MAE because a few cars are far from the line.
- **R²**: 1 is a perfect model, 0 is no better than always predicting the
  mean price, and a negative value is worse than that (an untrained model
  gets R² = -24.02 on this dataset).

| Option | Default | Meaning |
|---|---|---|
| `--file`, `-f` | *(required)* | dataset to evaluate the model on |
| `--model`, `-m` | `model.json` | thetas to evaluate |

### 📊 Graph (bonus)

```bash
uv run ft_linear_regression_graph.py -f data.csv
```

The graph shows:

- the cars as points (mileage, price);
- the **regression line**, from 0 km (where it crosses the price axis at θ0)
  to the highest mileage, with its formula in the legend;
- the **error of each car** as a grey segment between the point and the line:
  this is what gradient descent makes as small as possible;
- a **± RMSE band** around the line;
- θ0, θ1, R², MAE and RMSE in a box.

The figure is saved as a PNG file and displayed when a screen is available.

**After training**: the line follows the cars, and the errors are short.

![Graph of the trained model](assets/graph_trained.png)

**Before training** (θ0 = θ1 = 0): the model predicts 0 € for every car.
Every error is as long as the price itself, which gives R² = -24.02.

![Graph of the untrained model](assets/graph_untrained.png)

| Option | Default | Meaning |
|---|---|---|
| `--file`, `-f` | *(required)* | dataset to plot |
| `--model`, `-m` | `model.json` | thetas of the line |
| `--output`, `-o` | `output.png` | where to save the figure |

### 🧹 Code quality

The code passes `flake8`, `mypy --strict` and `pydocstyle`:

```bash
uvx flake8 *.py
uvx --with pandas-stubs --with numpy --with matplotlib mypy --strict *.py
uvx --from pydocstyle pydocstyle *.py
```

## ⚠️ Known limitations

- **Linear only**: the price of a car does not really fall in a straight
  line, which is why R² stays at 0.73.
- **Valid range**: the model is reliable only inside the mileages of the
  dataset (from ~22 000 to 240 000 km). Further out, the line keeps going
  down: it predicts 0 € around 396 000 km and negative prices after that.
- **Small dataset**: 24 cars, all used for training. The precision is
  measured on the same data, so it is optimistic for unseen cars.

## 📚 Resources

### 🔗 References

- [Andrew Ng — Machine Learning (Coursera)](https://www.coursera.org/learn/machine-learning)
  — linear regression and gradient descent, the basis of the subject.
- [Wikipedia — Gradient descent](https://en.wikipedia.org/wiki/Gradient_descent)
- [Wikipedia — Feature scaling](https://en.wikipedia.org/wiki/Feature_scaling)
  — standardisation vs min-max scaling.
- [Wikipedia — Coefficient of determination (R²)](https://en.wikipedia.org/wiki/Coefficient_of_determination)
- [Wikipedia — Root mean square deviation](https://en.wikipedia.org/wiki/Root_mean_square_deviation)
- [pandas documentation](https://pandas.pydata.org/docs/) — `read_csv`,
  `to_numeric`, `Series`.
- [matplotlib documentation](https://matplotlib.org/stable/) — `scatter`,
  `vlines`, `fill_between`.

### 🧠 AI Usage Disclosure

Claude Code (Anthropic) was used as a **mentor** on this project: it
explained the concepts (standardisation, gradient descent, converting the
thetas back to the real scale, the precision metrics), reviewed the code and
pointed out bugs, which were then fixed by the author. The training
algorithm was written by the author.

At the author's explicit request, it also wrote parts of the code: the input
validation, the lint and type fixes and docstrings, the precision program
messages, the graph details and this README. Every change was read, tested
against real runs and linter output, and can be explained by the author.
All final decisions, and responsibility for the code, remain with the author.
