"""
run_pipeline.py
───────────────
One-shot CLI runner: executes the full prediction pipeline without needing
Jupyter. Outputs:
  - data/processed/results_clean.csv
  - data/processed/elo_history.csv
  - data/processed/team_features.csv
  - data/processed/poisson_model.json
  - data/processed/classifier_model.pkl
  - outputs/predictions/upcoming_matches.csv
  - outputs/simulation_results/wc2026_sim_pretournament.csv
  - outputs/simulation_results/wc2026_sim_live.csv

Usage:
  python run_pipeline.py                 # Full run
  python run_pipeline.py --skip-features # Skip slow feature build
  python run_pipeline.py --sims 10000    # Faster simulation
"""
import argparse
import sys
import json
import pickle
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description="WC 2026 Predictor Pipeline")
    parser.add_argument("--skip-features", action="store_true", help="Skip feature matrix build")
    parser.add_argument("--skip-classifier", action="store_true", help="Skip XGBoost training")
    parser.add_argument("--sims", type=int, default=50_000, help="Number of MC simulations")
    parser.add_argument("--min-year", type=int, default=1993, help="Min year for training data")
    args = parser.parse_args()

    # ── Stage 1: Data Prep ────────────────────────────────────────────────
    print("\n" + "="*60)
    print("STAGE 1: Data Preparation")
    print("="*60)
    from src.data_prep import (
        build_clean_results, get_wc2026_played_matches,
        load_shootouts, load_confederations
    )
    results = build_clean_results(min_year=args.min_year, save=True)
    shootouts = load_shootouts()
    wc26_played = get_wc2026_played_matches(results)
    print(f"\nWC 2026 matches already recorded: {len(wc26_played)}")
    print(f"  Played: {len(wc26_played.dropna(subset=['home_score']))}")
    print(f"  Upcoming: {len(wc26_played[wc26_played['home_score'].isna()])}")

    # ── Stage 2: Elo ─────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("STAGE 2: Elo Rating Engine")
    print("="*60)
    from src.elo import build_elo_engine
    elo = build_elo_engine(results, save=True)
    print("\nTop 10 Elo ratings:")
    print(elo.rankings(min_matches=10).head(10).to_string(index=False))

    # ── Stage 3: Feature Matrix ────────────────────────────────────────────
    if not args.skip_features:
        print("\n" + "="*60)
        print("STAGE 3: Feature Matrix (this takes several minutes...)")
        print("="*60)
        from src.features import build_feature_matrix, FEATURE_COLS
        try:
            conf_df = load_confederations()
        except FileNotFoundError:
            conf_df = None
        features = build_feature_matrix(results, elo, conf_df, verbose=True)
        features.to_csv(ROOT / "data" / "processed" / "team_features.csv", index=False)
        print(f"Feature matrix: {features.shape}")
    else:
        print("\nSkipping feature matrix build (--skip-features).")
        feature_path = ROOT / "data" / "processed" / "team_features.csv"
        if feature_path.exists():
            import pandas as pd
            features = pd.read_csv(feature_path, parse_dates=["date"])
            print(f"Loaded existing features: {features.shape}")
        else:
            features = None

    # ── Stage 4: Poisson Model ────────────────────────────────────────────
    print("\n" + "="*60)
    print("STAGE 4: Dixon-Coles Poisson Model")
    print("="*60)
    from src.models.poisson_model import DixonColesModel
    poisson = DixonColesModel(xi=0.0018)
    poisson.fit(results, min_year=2006, verbose=True)
    poisson.save()

    print("\nSample predictions:")
    for h, a in [("Argentina", "France"), ("Brazil", "England"), ("Spain", "Morocco")]:
        try:
            pw, pd_, pl = poisson.predict_wdl(h, a, neutral=True)
            print(f"  {h:15s} vs {a:15s}: W={pw:.1%} D={pd_:.1%} L={pl:.1%}")
        except Exception as e:
            print(f"  {h} vs {a}: {e}")

    # ── Stage 5: Classifier (optional) ────────────────────────────────────
    clf = None
    if not args.skip_classifier and features is not None:
        print("\n" + "="*60)
        print("STAGE 5: XGBoost W/D/L Classifier")
        print("="*60)
        from src.models.classifier_model import WDLClassifier, ranked_probability_score, time_split
        from src.features import get_feature_cols
        cols = get_feature_cols()
        X_train, y_train, X_val, y_val = time_split(features, "2023-01-01", "2025-01-01")
        print(f"Train: {len(X_train):,}  Val: {len(X_val):,}")
        clf = WDLClassifier(feature_cols=cols)
        clf.fit(X_train, y_train, eval_set=(X_val, y_val))
        probs = clf.predict_proba(X_val)
        rps = ranked_probability_score(probs, y_val)
        print(f"Validation RPS: {rps:.4f}")
        clf.save()
    else:
        clf_path = ROOT / "data" / "processed" / "classifier_model.pkl"
        if clf_path.exists():
            # The model was saved when WDLClassifier lived in __main__, so we
            # need a custom Unpickler that remaps __main__.WDLClassifier to its
            # real home in src.models.classifier_model.
            from src.models.classifier_model import WDLClassifier as _WDLClassifier

            class _FixedUnpickler(pickle.Unpickler):
                def find_class(self, module, name):
                    if name == "WDLClassifier":
                        return _WDLClassifier
                    return super().find_class(module, name)

            with open(clf_path, "rb") as f:
                clf = _FixedUnpickler(f).load()
            print("\nLoaded existing classifier model.")

    # ── Stage 6: Ensemble + Simulation ────────────────────────────────────
    print("\n" + "="*60)
    print(f"STAGE 6: Tournament Simulation ({args.sims:,} iterations)")
    print("="*60)
    from src.ensemble import EnsemblePredictor
    from src.simulate import TournamentSimulator, load_bracket
    try:
        conf_df = load_confederations()
    except FileNotFoundError:
        conf_df = None

    ensemble = EnsemblePredictor(
        poisson_model=poisson,
        classifier_model=clf,
        elo_engine=elo,
        poisson_weight=0.55 if clf else 1.0,
        confederations_df=conf_df,
        results_df=results,
    )

    bracket = load_bracket()
    sim = TournamentSimulator(
        bracket=bracket,
        predictor=ensemble,
        shootouts_df=shootouts,
        live_results_df=wc26_played,
        n_simulations=args.sims,
    )

    # Pre-tournament
    print("\n--- PRE-TOURNAMENT (prior) ---")
    pre = sim.run(use_live_results=False, seed=42)
    print(pre.head(15)[["team", "winner_pct", "final_pct", "sf_pct"]].to_string(index=False))

    # Live-updated
    print("\n--- LIVE-UPDATED ---")
    live = sim.run(use_live_results=True, seed=42)
    print(live.head(15)[["team", "winner_pct", "final_pct", "sf_pct"]].to_string(index=False))

    # ── Stage 7: Upcoming match predictions ───────────────────────────────
    print("\n" + "="*60)
    print("STAGE 7: Upcoming Match Predictions")
    print("="*60)
    upcoming = wc26_played[wc26_played["home_score"].isna()]
    rows = []
    for _, row in upcoming.iterrows():
        h, a = row["home_team"], row["away_team"]
        try:
            pw, pd_, pl = ensemble.predict_wdl(h, a, date=row["date"], neutral=True)
        except Exception:
            pw, pd_, pl = poisson.predict_wdl(h, a, neutral=True)
        rows.append({
            "Date": str(row["date"].date()),
            "Home": h, "Away": a,
            "P(Home Win)": f"{pw:.1%}",
            "P(Draw)": f"{pd_:.1%}",
            "P(Away Win)": f"{pl:.1%}",
            "Favourite": h if pw > pl + 0.05 else (a if pl > pw + 0.05 else "Pick'em"),
        })

    import pandas as pd
    pred_df = pd.DataFrame(rows)
    out_path = ROOT / "outputs" / "predictions" / "upcoming_matches.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(out_path, index=False)
    print(pred_df.to_string(index=False))
    print(f"\nSaved -> {out_path}")

    print("\n" + "="*60)
    print("Pipeline complete! Check outputs/ for results.")
    print("  Run 'jupyter lab --notebook-dir=notebooks' to explore.")
    print("="*60)


if __name__ == "__main__":
    main()
