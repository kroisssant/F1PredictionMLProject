# F1 lap time predictor

Predicts how far behind the fastest car each driver's next lap will be (`delta_fastest`, in seconds), from lap-by-lap race data. Built for the Machine Learning course at Vrije Universiteit Amsterdam.

## Data

`build_dataset.ipynb` builds the dataset from the Jolpica F1 data (1950 to 2025) and the [FastF1](https://github.com/theOehrly/Fast-F1) API:

- one row per driver per lap: **191K rows, 29 features**
- race state: position, gaps to the leader and to the cars ahead and behind, pit laps, flags, laps since the last flag change
- tyres and weather: compound, tyre age, air and track temperature, wind
- circuit layout: number of slow, medium and high-speed corners
- strength ratings: Elo ratings for every driver, constructor and engine supplier, computed over the whole championship history

The finished CSVs are in `export/`.

## Models

All four models share the same data split by season, so no future race leaks into training:

- train: 2018 to 2023
- validation: 2024
- test: 2025

| Model | Input |
|---|---|
| Linear regression | flat feature vector |
| XGBoost | flat feature vector |
| GRU | sequence of past laps |
| Temporal Fusion Transformer | past laps, plus static driver, car and circuit features |

Each model is tuned with Optuna on expanding-window cross-validation (`train_all.py`). The code for each model is in `models/`.

## Results

Test season 2025:

| Model | RMSE (s) | MAE (s) | R² | 95th pct. error (s) |
|---|---|---|---|---|
| Linear regression | 8.74 | 6.48 | -1.34 | 17.22 |
| XGBoost | 11.40 | 2.04 | -2.98 | 6.70 |
| GRU | 6.11 | 3.34 | -0.03 | 11.85 |
| **TFT** | **4.54** | **1.51** | **0.42** | **5.98** |

The TFT is the only model with a positive R², and it cuts RMSE by 48% against the linear baseline.

Most of the remaining error comes from pit stops. On laps without a pit stop, the TFT's mean error is 1.2 s; on pit-stop laps it rises to 6 to 7 s. `model_analysis.ipynb` breaks the error down by tyre compound, tyre age, flag, lap number and pit situation. The plots are in `images/`.

![Metrics comparison](images/metrics_comparison.png)

## Run it

```bash
pip install -r requirements.txt
python train_all.py            # tune and train all four models, save checkpoints
jupyter notebook model_analysis.ipynb
```

`build_dataset.ipynb` rebuilds `export/` from scratch. It needs the FastF1 cache and takes a while.

## Stack

Python, pandas, scikit-learn, XGBoost, PyTorch, Optuna, FastF1, matplotlib, seaborn.
