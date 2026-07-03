import sys, json
sys.path.insert(0, '.')
import pandas as pd, time
from src.elo import EloEngine
from src.features import build_feature_matrix, FEATURE_COLS
from src.data_prep import load_confederations

df = pd.read_csv('data/processed/results_clean.csv', parse_dates=['date'])
elo = EloEngine()
with open('data/processed/elo_current.json') as f:
    elo._ratings = json.load(f)
elo._history = pd.read_csv('data/processed/elo_history.csv', parse_dates=['date'])
conf = load_confederations()

t0 = time.time()
feats = build_feature_matrix(df, elo, conf, verbose=True)
feats.to_csv('data/processed/team_features.csv', index=False)
elapsed = time.time() - t0
print(f'Done in {elapsed:.1f}s  shape={feats.shape}')
print(feats[FEATURE_COLS].describe().round(3).to_string())
