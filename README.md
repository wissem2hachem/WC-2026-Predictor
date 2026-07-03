# WC 2026 Predictor

A Python machine-learning project for predicting international football match outcomes and simulating the 2026 FIFA World Cup.

The project combines historical match data, Elo ratings, rolling form features, head-to-head stats, a Dixon-Coles Poisson goal model, an XGBoost win/draw/loss classifier, and Monte Carlo tournament simulation.

## Features

- Clean and process international match results
- Build point-in-time Elo ratings for national teams
- Generate machine-learning features such as form, goals, H2H, tournament weight, and neutral venue
- Train a win/draw/loss classifier
- Fit a Dixon-Coles Poisson model for score and match probabilities
- Blend model outputs with an ensemble predictor
- Simulate the 2026 World Cup in pre-tournament and live-updated modes
- View results in a local browser dashboard

## Project Structure

```text
wc2026-predictor/
  config/
    wc2026_bracket.yaml
  data/
    raw/                 Original input CSV files
    external/            Hand-curated reference files
    processed/           Generated model/data artifacts
  notebooks/             Exploration and analysis notebooks
  outputs/
    predictions/         Match prediction CSVs
    simulation_results/  Tournament simulation CSVs
  scripts/               Convenience scripts
  src/                   Main Python package
    data_prep.py
    elo.py
    features.py
    ensemble.py
    simulate.py
    backtest.py
    models/
      classifier_model.py
      poisson_model.py
  web/                   Local dashboard frontend
  interface_server.py    Local dashboard server
  run_pipeline.py        Full pipeline runner
  requirements.txt
```

## Setup

From the project folder:

```cmd
cd "C:\Users\ASUS\Desktop\machine learning\wc2026-predictor"
```

If you are using Command Prompt, activate the virtual environment with:

```cmd
.\venv\Scripts\activate.bat
```

If you are using PowerShell, activate it with:

```powershell
.\venv\Scripts\Activate.ps1
```

You can also avoid activation and run the venv Python directly:

```cmd
.\venv\Scripts\python.exe run_pipeline.py
```

If dependencies are missing, install them with:

```cmd
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run The Full Pipeline

```cmd
.\venv\Scripts\python.exe run_pipeline.py
```

This runs:

1. Data preparation
2. Elo rating generation
3. Feature matrix generation
4. Poisson model fitting
5. Classifier training
6. Ensemble setup
7. World Cup simulation
8. Prediction CSV export

For a faster simulation run:

```cmd
.\venv\Scripts\python.exe run_pipeline.py --sims 10000
```

To reuse existing features and skip the slower feature-build step:

```cmd
.\venv\Scripts\python.exe run_pipeline.py --skip-features --sims 10000
```

## Run Individual Steps

```cmd
.\venv\Scripts\python.exe -m src.data_prep
.\venv\Scripts\python.exe -m src.elo
.\venv\Scripts\python.exe -m src.features
.\venv\Scripts\python.exe -m src.models.poisson_model
.\venv\Scripts\python.exe -m src.models.classifier_model
.\venv\Scripts\python.exe -m src.simulate
```

Run only the simulation using saved models:

```cmd
.\venv\Scripts\python.exe scripts\run_simulation_only.py
```

Run historical backtests:

```cmd
.\venv\Scripts\python.exe -m src.backtest
```

## Local Dashboard Interface

Start the dashboard server:

```cmd
.\venv\Scripts\python.exe interface_server.py
```

Then open:

```text
http://127.0.0.1:8765
```

The interface shows:

- Live vs pre-tournament probabilities
- Top contenders
- Searchable team table
- Stage-by-stage probability bars
- Live vs pre-tournament winner delta
- Upcoming match predictions when available

## Important Outputs

```text
data/processed/results_clean.csv
data/processed/elo_history.csv
data/processed/elo_current.json
data/processed/team_features.csv
data/processed/poisson_model.json
data/processed/classifier_model.pkl
outputs/simulation_results/wc2026_sim_pretournament.csv
outputs/simulation_results/wc2026_sim_live.csv
outputs/predictions/upcoming_matches.csv
outputs/predictions/upcoming_r32_matches.csv
```

The main result file for current tournament odds is:

```text
outputs/simulation_results/wc2026_sim_live.csv
```

## Modeling Overview

### Elo

`src/elo.py` builds team ratings from historical results. Tournament importance changes the K-factor, and home advantage is removed for neutral matches.

### Feature Matrix

`src/features.py` creates one row per match with:

- Elo ratings and Elo difference
- Recent form over last 5 and 10 matches
- Rolling goal scoring and conceding rates
- Head-to-head records
- Neutral venue flag
- Tournament weight
- Confederation matchups

### Poisson Model

`src/models/poisson_model.py` fits a Dixon-Coles style model to estimate expected goals and win/draw/loss probabilities.

### Classifier

`src/models/classifier_model.py` trains a boosted tree classifier for home win, draw, and away win probabilities.

### Ensemble

`src/ensemble.py` blends the Poisson and classifier probabilities into a final prediction.

### Tournament Simulation

`src/simulate.py` runs Monte Carlo simulations of the 2026 World Cup using the bracket configuration in:

```text
config/wc2026_bracket.yaml
```

## Notes

- `data/raw/` contains the original source CSVs and should not be edited manually.
- `data/processed/` files are generated by the pipeline.
- `outputs/` files are generated by predictions and simulations.
- If `python run_pipeline.py` cannot find packages, use `.\venv\Scripts\python.exe run_pipeline.py` to guarantee the project venv is used.