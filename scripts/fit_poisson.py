import sys
sys.path.insert(0, '.')
import pandas as pd, time
from src.models.poisson_model import DixonColesModel

df = pd.read_csv('data/processed/results_clean.csv', parse_dates=['date'])
t0 = time.time()
model = DixonColesModel(xi=0.0018)
model.fit(df, min_year=2006, verbose=True)
model.save()
elapsed = time.time() - t0
print(f'Fit time: {elapsed:.1f}s  |  teams: {len(model.teams_)}')
print('Top attack:', model.top_attack(8))
print('Top defence:', model.top_defence(6))
print()
matchups = [
    ('Argentina', 'France'),
    ('Brazil', 'England'),
    ('Spain', 'Morocco'),
    ('Germany', 'Portugal'),
    ('United States', 'Belgium'),
    ('Mexico', 'England'),
    ('Brazil', 'Norway'),
    ('Paraguay', 'France'),
]
for h, a in matchups:
    try:
        pw, pd_, pl = model.predict_wdl(h, a, neutral=True)
        xg = model.predict_match_goals(h, a, neutral=True)
        print(f'  {h:22} vs {a:22}: W={pw:.1%} D={pd_:.1%} L={pl:.1%}  xG={xg["home_xg"]:.2f}-{xg["away_xg"]:.2f}')
    except Exception as e:
        print(f'  {h} vs {a}: {e}')
