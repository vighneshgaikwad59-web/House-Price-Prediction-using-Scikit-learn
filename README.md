# Housing Price Predictor

A beginner-friendly machine learning project that predicts house prices
using a **Random Forest** model and the California Housing dataset from scikit-learn.

## Project structure

| File | What it does |
|------|--------------|
| `explore.py` | Looks at the data: shape, first rows, statistics, missing values |
| `train.py` | Trains the model, prints the error, saves `model.joblib` |
| `main.py` | Loads the saved model and predicts the price of one house |
| `pyproject.toml` | Project settings and required libraries |

## Setup

```bash
pip install scikit-learn pandas joblib
```

Or with [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

## How to run

```bash
python explore.py   # 1. understand the data
python train.py     # 2. train and save the model
python main.py      # 3. predict a price
```

## How it works

1. **Load** the data (20,640 houses, 8 features each).
2. **Split** it: 80% for training, 20% for testing.
3. **Train** a Random Forest of 100 decision trees.
4. **Test** on the hidden 20% and measure the error.
5. **Save** the model so it can be reused without retraining.

## Features used

`MedInc`, `HouseAge`, `AveRooms`, `AveBedrms`, `Population`, `AveOccup`, `Latitude`, `Longitude`

## Metrics

- **MAE**: the average mistake in dollars (lower is better).
- **R2**: how much of the price pattern the model explains (closer to 1 is better).

## Note

Prices in this dataset are in units of $100,000, and the data comes from 1990 California,
so the predicted values are not current market prices.
