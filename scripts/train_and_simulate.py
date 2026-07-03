"""
scripts/train_and_simulate.py
──────────────────────────────
Run after build_features.py completes.
Trains XGBoost classifier, then runs the full WC 2026 Monte Carlo simulation
in both pre-tournament and live-updated modes. Prints upcoming match predictions.
"""
import sys, json, pickle
sys.path.insert(0, '.')

import pandas as pd
import numpy as np

# ── 1. Load features ──────────────────────────────────────────────────────
print("=" * 60)
print("STEP 1: Loading feature matrix")
print("=" * 60)
from src.features import get_feature_cols
from src.models.classifier_model import WDLClassifier, ranked_probability_score, brier_score, time_split

features = pd.read_csv('data/processed/team_features.csv', parse_dates=['date'])
print(f"  Feature matrix: {features.shape}")
cols = get_feature_cols()

X_train, y_train, X_val, y_val = time_split(features, '2023-01-01', '2025-06-01')
print(f"  Train: {len(X_train):,}  Val: {len(X_val):,}")

# ── 2. Train XGBoost ──────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 2: Training XGBoost W/D/L Classifier")
print("=" * 60)
clf = WDLClassifier(feature_cols=cols)
clf.fit(X_train, y_train, eval_set=(X_val, y_val))

probs_val = clf.predict_proba(X_val)
rps  = ranked_probability_score(probs_val, y_val)
bs   = brier_score(probs_val, y_val)
print(f"\n  Validation RPS:   {rps:.4f}  (target < 0.25)")
print(f"  Validation Brier: {bs:.4f}")

print("\n  Top 12 feature importances:")
fi = clf.feature_importance()
print(fi.head(12).to_string(index=False))

clf.save()

# ── 3. Build ensemble ─────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 3: Building Ensemble Predictor")
print("=" * 60)
from src.elo import EloEngine
from src.models.poisson_model import DixonColesModel
from src.ensemble import EnsemblePredictor
from src.data_prep import (
    build_clean_results, get_wc2026_played_matches,
    load_shootouts, load_confederations
)

results = build_clean_results(min_year=1993, save=False)
shootouts = load_shootouts()
wc26_played = get_wc2026_played_matches(results)

elo = EloEngine()
with open('data/processed/elo_current.json') as f:
    elo._ratings = json.load(f)
elo._history = pd.read_csv('data/processed/elo_history.csv', parse_dates=['date'])

poisson = DixonColesModel.load('data/processed/poisson_model.json')
conf_df = load_confederations()

ensemble = EnsemblePredictor(
    poisson_model=poisson,
    classifier_model=clf,
    elo_engine=elo,
    poisson_weight=0.55,
    confederations_df=conf_df,
    results_df=results,
)
print("  Ensemble ready  (Poisson weight=0.55, XGBoost weight=0.45)")

# ── 4. Upcoming match predictions ─────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 4: Upcoming Match Predictions (R32 remaining)")
print("=" * 60)
upcoming = wc26_played[wc26_played['home_score'].isna()].copy()
print(f"  Upcoming matches found: {len(upcoming)}")

rows = []
for _, row in upcoming.iterrows():
    h, a = str(row['home_team']), str(row['away_team'])
    try:
        pw, pd_, pl = ensemble.predict_wdl(h, a, date=row['date'], neutral=True)
    except Exception as ex:
        print(f"    Ensemble failed for {h} vs {a}: {ex}. Falling back to Poisson.")
        try:
            pw, pd_, pl = poisson.predict_wdl(h, a, neutral=True)
        except Exception:
            pw, pd_, pl = 1/3, 1/3, 1/3

    try:
        xg = poisson.predict_match_goals(h, a, neutral=True)
        xg_str = f'{xg["home_xg"]:.2f} - {xg["away_xg"]:.2f}'
    except Exception:
        xg_str = 'N/A'

    fav = h if pw > pl + 0.05 else (a if pl > pw + 0.05 else "Pick'em")
    rows.append({
        'Date'        : str(row['date'].date()),
        'Home'        : h,
        'Away'        : a,
        'P(Home Win)' : f'{pw:.1%}',
        'P(Draw)'     : f'{pd_:.1%}',
        'P(Away Win)' : f'{pl:.1%}',
        'xG (H-A)'    : xg_str,
        'Favourite'   : fav,
    })

pred_df = pd.DataFrame(rows)
if len(pred_df):
    print(pred_df.to_string(index=False))
    import os; os.makedirs('outputs/predictions', exist_ok=True)
    pred_df.to_csv('outputs/predictions/upcoming_r32_matches.csv', index=False)
    print("\n  Saved -> outputs/predictions/upcoming_r32_matches.csv")
else:
    print("  No upcoming matches found (all results may already be in results.csv)")

# ── 5. Tournament simulation ───────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 5: Monte Carlo Tournament Simulation (10,000 iterations)")
print("=" * 60)
from src.simulate import TournamentSimulator, load_bracket

bracket = load_bracket()
sim = TournamentSimulator(
    bracket=bracket,
    predictor=ensemble,
    shootouts_df=shootouts,
    live_results_df=wc26_played,
    n_simulations=10_000,
)

# Pre-tournament priors
pre = sim.run(use_live_results=False, seed=42)
print("\n  === PRE-TOURNAMENT TOP 16 ===")
print(pre.head(16)[['team','winner_pct','final_pct','sf_pct','r16_pct']].to_string(index=False))

# Live-updated
live = sim.run(use_live_results=True, seed=42)
print("\n  === LIVE-UPDATED TOP 16 ===")
print(live.head(16)[['team','winner_pct','final_pct','sf_pct','r16_pct']].to_string(index=False))

# Side-by-side comparison
print("\n  === PRE vs LIVE — Winner Probability Change ===")
merged = pre[['team','winner_pct']].rename(columns={'winner_pct':'pre_pct'}).merge(
    live[['team','winner_pct']].rename(columns={'winner_pct':'live_pct'}), on='team'
)
merged['delta'] = merged['live_pct'] - merged['pre_pct']
merged = merged[merged['pre_pct'] > 0.5].sort_values('live_pct', ascending=False)
print(merged.to_string(index=False))

print("\n" + "=" * 60)
print("All done! Check outputs/ directory for saved results.")
print("=" * 60)
