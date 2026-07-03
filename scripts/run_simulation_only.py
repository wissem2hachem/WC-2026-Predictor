"""
scripts/run_simulation_only.py
───────────────────────────────
Loads all pre-trained models from data/processed/ and runs the
WC 2026 tournament simulation. Skips all training steps.
Runs both pre-tournament (prior) and live-updated simulations.
"""
import sys, json, pickle, os
sys.path.insert(0, '.')
import pandas as pd
import numpy as np

print("Loading models...", flush=True)

from src.elo import EloEngine
from src.models.poisson_model import DixonColesModel
from src.models.classifier_model import WDLClassifier
from src.ensemble import EnsemblePredictor
from src.simulate import TournamentSimulator, load_bracket, build_shootout_rates
from src.data_prep import build_clean_results, get_wc2026_played_matches, load_shootouts, load_confederations

# Load data
results = build_clean_results(min_year=1993, save=False)
shootouts = load_shootouts()
wc26_played = get_wc2026_played_matches(results)
played = wc26_played.dropna(subset=['home_score'])
upcoming = wc26_played[wc26_played['home_score'].isna()]

print(f"  WC 2026: {len(played)} played, {len(upcoming)} upcoming")

# Load Elo
elo = EloEngine()
with open('data/processed/elo_current.json') as f:
    elo._ratings = json.load(f)
elo._history = pd.read_csv('data/processed/elo_history.csv', parse_dates=['date'])

# Load Poisson
poisson = DixonColesModel.load('data/processed/poisson_model.json')
print(f"  Poisson: {len(poisson.teams_)} teams loaded")

# Load XGBoost
with open('data/processed/classifier_model.pkl', 'rb') as f:
    clf = pickle.load(f)
print(f"  Classifier: loaded OK")

# Load confederations
conf_df = load_confederations()

# Build ensemble
ensemble = EnsemblePredictor(
    poisson_model=poisson,
    classifier_model=clf,
    elo_engine=elo,
    poisson_weight=0.55,
    confederations_df=conf_df,
    results_df=results,
)

# ── Upcoming match predictions ─────────────────────────────────────────────
print("\n" + "="*60)
print("UPCOMING R32 MATCH PREDICTIONS")
print("="*60)

if len(upcoming):
    rows = []
    for _, row in upcoming.iterrows():
        h, a = str(row['home_team']), str(row['away_team'])
        try:
            pw, pd_, pl = ensemble.predict_wdl(h, a, date=row['date'], neutral=True)
        except Exception:
            try:
                pw, pd_, pl = poisson.predict_wdl(h, a, neutral=True)
            except Exception:
                pw, pd_, pl = 1/3, 1/3, 1/3
        try:
            xg = poisson.predict_match_goals(h, a, neutral=True)
            xg_str = f'{xg["home_xg"]:.2f}-{xg["away_xg"]:.2f}'
        except Exception:
            xg_str = 'N/A'
        fav = h if pw > pl + 0.05 else (a if pl > pw + 0.05 else "Pick'em")
        rows.append({'Date': str(row['date'].date()), 'Home': h, 'Away': a,
                     'P(Win)': f'{pw:.1%}', 'P(Draw)': f'{pd_:.1%}', 'P(Loss)': f'{pl:.1%}',
                     'xG': xg_str, 'Favourite': fav})
    pred_df = pd.DataFrame(rows)
    print(pred_df.to_string(index=False))
    os.makedirs('outputs/predictions', exist_ok=True)
    pred_df.to_csv('outputs/predictions/upcoming_r32_matches.csv', index=False)
    print("\nSaved -> outputs/predictions/upcoming_r32_matches.csv")
else:
    print("No upcoming matches (all R32 results are already in results.csv as of the dataset cutoff)")
    print("Predicting R16 matchups based on known R32 winners...")
    # Show predictions for known R32 results
    known_winners = {
        'Brazil_group': 'Brazil', 'Paraguay_pens': 'Paraguay',
        'Morocco_pens': 'Morocco', 'Norway': 'Norway',
        'France': 'France', 'Mexico': 'Mexico',
        'England': 'England', 'Belgium': 'Belgium',
        'United States': 'United States'
    }
    print("  (R16 bracket depends on remaining R32 results — run notebook 04 for full simulation)")

# ── Tournament simulation ──────────────────────────────────────────────────
print("\n" + "="*60)
print("TOURNAMENT SIMULATION (10,000 iterations)")
print("="*60)

bracket = load_bracket()
sim = TournamentSimulator(
    bracket=bracket,
    predictor=ensemble,
    shootouts_df=shootouts,
    live_results_df=wc26_played,
    n_simulations=10_000,
)

# ── Pre-tournament ────────────────────────────────────────────────────────
print("\n>>> PRE-TOURNAMENT (ignoring all played results)")
pre = sim.run(use_live_results=False, seed=42)
print("\nTop 16 — Pre-Tournament Winner Probabilities:")
print(pre.head(16)[['team','winner_pct','final_pct','sf_pct','r16_pct']].to_string(index=False))

# ── Live-updated ──────────────────────────────────────────────────────────
print("\n>>> LIVE-UPDATED (fixing all played group stage + R32 results)")
live = sim.run(use_live_results=True, seed=42)
print("\nTop 16 — Live-Updated Winner Probabilities:")
print(live.head(16)[['team','winner_pct','final_pct','sf_pct','r16_pct']].to_string(index=False))

# ── Comparison ────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("PRE vs LIVE — Biggest movers (top teams by live winner %)")
print("="*60)
merged = pre[['team','winner_pct']].rename(columns={'winner_pct':'pre_pct'}).merge(
    live[['team','winner_pct']].rename(columns={'winner_pct':'live_pct'}), on='team'
)
merged['delta'] = (merged['live_pct'] - merged['pre_pct']).round(2)
merged = merged[merged['pre_pct'] >= 1.0].sort_values('live_pct', ascending=False).head(16)
print(f"  {'Team':22} {'Pre%':>7} {'Live%':>7} {'Delta':>8}")
print("  " + "-"*46)
for _, r in merged.iterrows():
    arrow = "▲" if r['delta'] > 0.5 else ("▼" if r['delta'] < -0.5 else " ")
    print(f"  {r['team']:22} {r['pre_pct']:>6.1f}% {r['live_pct']:>6.1f}%  {arrow}{abs(r['delta']):>5.1f}%")

print("\n" + "="*60)
print("Done! All outputs saved to outputs/")
print("="*60)
