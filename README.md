# Markov chain + diagonalization on Magnificent Seven stocks

Code for the IF2123 paper *Application of Markov Chains and Matrix Diagonalization in Predicting US Tech Stock Movements*.

## Files

- `markov.py`: states, transition matrix, diagonalization, steady state
- `run_experiment.py`: runs everything and writes `results/` and `figures/`
- `fetch_data.py`: downloads the price data into `data/mag7_adjclose.csv` (needs `yfinance`)

## Run

```
pip install -r requirements.txt yfinance
python fetch_data.py
python run_experiment.py
```

The price data itself is not included in this repository because Yahoo Finance does not allow its data to be redistributed. `fetch_data.py` downloads daily adjusted closes for 4 Jan 2021 to 2 Dec 2026. Yahoo occasionally revises old adjusted prices, so a fresh download can differ very slightly from the data used in the paper.

Tested with Python 3.13 and the versions in `requirements.txt`.

## Setup

- States from the daily return r: Down (r < -0.5%), Flat (-0.5% <= r < 0.5%), Up (r >= 0.5%). The 5-state variant adds cuts at plus/minus 2%.
- When two states are equally likely, the prediction goes to the one that was more frequent in training.
- P is built from 2021 to 2025. The year 2026 is used only for testing.
- P^n is computed as Q D^n Q^-1. The steady state is the eigenvector of P^T for eigenvalue 1, cross-checked against the rows of P^200.
