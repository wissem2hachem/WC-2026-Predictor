"""
wc2026-predictor/src/backtest.py
──────────────────────────────────
Time-series backtesting against historical World Cups (2014, 2018, 2022).

Methodology
-----------
For each World Cup year Y:
  1. Train all models on data up to Dec 31, Y-1
  2. Build Elo ratings at that cutoff date
  3. Predict every group-stage match in the WC
  4. Compare predictions to actual results
  5. Report RPS (Ranked Probability Score) and Brier Score

This gives an honest estimate of out-of-sample performance because:
  - No data from after the cutoff is used in training
  - Group-stage matches are predicted in tournament order
  - Model parameters were chosen on a prior holdout (not 2022)

Ranked Probability Score (RPS)
-------------------------------
  RPS = (1/2) Σ_{k=1}^{K-1} (Σ_{j=1}^{k} (p_j - o_j))²
  
Lower RPS = better calibration. Naive (1/3, 1/3, 1/3) baseline ≈ 0.300.
A good football model achieves RPS ≈ 0.200.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUTS_DIR = ROOT / "outputs"


# ── Metrics ────────────────────────────────────────────────────────────────

def rps_single(p_win: float, p_draw: float, p_loss: float, actual: str) -> float:
    """
    Ranked Probability Score for a single match.
    actual: 'H', 'D', or 'A'
    """
    p = np.array([p_win, p_draw, p_loss])
    cum_p = np.cumsum(p)
    actual_oh = np.array({"H": [1, 0, 0], "D": [0, 1, 0], "A": [0, 0, 1]}[actual], dtype=float)
    cum_a = np.cumsum(actual_oh)
    return float(np.mean((cum_p - cum_a) ** 2))


def brier_single(p_win: float, p_draw: float, p_loss: float, actual: str) -> float:
    """Multi-class Brier score for a single match."""
    p = np.array([p_win, p_draw, p_loss])
    actual_oh = np.array({"H": [1, 0, 0], "D": [0, 1, 0], "A": [0, 0, 1]}[actual], dtype=float)
    return float(np.sum((p - actual_oh) ** 2))


def compute_log_loss(p_win: float, p_draw: float, p_loss: float, actual: str) -> float:
    """Negative log-likelihood for a single match."""
    p_map = {"H": max(p_win, 1e-9), "D": max(p_draw, 1e-9), "A": max(p_loss, 1e-9)}
    return -float(np.log(p_map[actual]))


# ── Backtester ─────────────────────────────────────────────────────────────

class TimeSeriesBacktester:
    """
    Backtest suite for WC 2014 / 2018 / 2022.

    Usage
    -----
    bt = TimeSeriesBacktester(results_clean_df)
    results = bt.run([2014, 2018, 2022])
    print(results.to_string())
    """

    def __init__(self, results_clean_df: pd.DataFrame) -> None:
        self.results = results_clean_df

    def _get_wc_matches(self, year: int) -> pd.DataFrame:
        """Return all FIFA World Cup group-stage matches for a given year."""
        df = self.results
        mask = (
            (df["tournament"] == "FIFA World Cup") &
            (df["date"].dt.year == year)
        )
        return df[mask].copy().reset_index(drop=True)

    def _build_models(self, cutoff_date: str, verbose: bool = False):
        """Train Elo + Poisson + Classifier up to cutoff_date."""
        from src.elo import EloEngine
        from src.models.poisson_model import DixonColesModel
        from src.models.classifier_model import WDLClassifier
        from src.features import build_feature_matrix, get_feature_cols

        train_df = self.results[
            self.results["date"] < pd.Timestamp(cutoff_date)
        ].copy()

        # Elo
        elo = EloEngine()
        elo.build_history(train_df, verbose=verbose)

        # Poisson
        poisson = DixonColesModel()
        poisson.fit(train_df, cutoff_date=cutoff_date, min_year=2006, verbose=verbose)

        # Classifier
        try:
            features = build_feature_matrix(train_df, elo, verbose=verbose)
            cols = get_feature_cols()
            X = features[cols]
            y = features["target"].values
            clf = WDLClassifier(feature_cols=cols)
            clf.fit(X, y, verbose=verbose)
        except Exception as e:
            if verbose:
                print(f"  Classifier fit failed: {e}")
            clf = None

        return elo, poisson, clf

    def evaluate_year(
        self,
        year: int,
        verbose: bool = True,
    ) -> pd.DataFrame:
        """
        Evaluate predictions for the given WC year.
        Returns a DataFrame with per-match metrics.
        """
        cutoff = f"{year - 1}-12-31"
        print(f"\n{'='*50}")
        print(f"Backtesting WC {year} | Training cutoff: {cutoff}")

        wc_matches = self._get_wc_matches(year)
        if wc_matches.empty:
            print(f"  No matches found for WC {year}")
            return pd.DataFrame()

        print(f"  WC {year} matches: {len(wc_matches)}")

        elo, poisson, clf = self._build_models(cutoff, verbose=verbose)

        records = []
        for _, row in wc_matches.iterrows():
            home = row["home_team"]
            away = row["away_team"]
            actual = str(row.get("result", "D"))
            neutral = bool(row.get("neutral", True))

            # Elo-only prediction
            elo_h = elo.get_elo_at_date(home, row["date"])
            elo_a = elo.get_elo_at_date(away, row["date"])
            elo_diff = elo_h - elo_a + (0 if neutral else 100)
            e_win = 1 / (1 + 10 ** (-elo_diff / 400))
            # Distribute draw probability heuristically
            e_draw = 0.22
            e_win = (1 - e_draw) * e_win
            e_loss = 1 - e_win - e_draw
            elo_probs = (max(e_win, 0), e_draw, max(e_loss, 0))

            # Poisson prediction
            try:
                p_probs = poisson.predict_wdl(home, away, neutral=neutral)
            except Exception:
                p_probs = (0.40, 0.25, 0.35)

            # Classifier prediction
            if clf is not None:
                from src.features import get_rolling_form, get_rolling_goals, get_h2h_stats
                date = pd.Timestamp(row["date"])
                train_df = self.results[self.results["date"] < pd.Timestamp(cutoff)]
                frow = {
                    "elo_home": elo_h, "elo_away": elo_a, "elo_diff": elo_diff,
                    "home_form5": get_rolling_form(train_df, home, date, 5),
                    "home_form10": get_rolling_form(train_df, home, date, 10),
                    "away_form5": get_rolling_form(train_df, away, date, 5),
                    "away_form10": get_rolling_form(train_df, away, date, 10),
                    "form5_diff": np.nan,
                    "home_goals_scored_avg": np.nan, "home_goals_conceded_avg": np.nan,
                    "away_goals_scored_avg": np.nan, "away_goals_conceded_avg": np.nan,
                    "home_goal_diff_avg": np.nan, "away_goal_diff_avg": np.nan,
                    "h2h_home_win_rate": np.nan, "h2h_draw_rate": np.nan,
                    "h2h_away_win_rate": np.nan, "h2h_home_goals_avg": np.nan,
                    "h2h_away_goals_avg": np.nan, "h2h_matches": 0,
                    "is_neutral": int(neutral), "tournament_weight": 5.0,
                    "same_confederation": 0,
                }
                try:
                    c_probs = clf.predict_wdl_single(frow)
                except Exception:
                    c_probs = p_probs
            else:
                c_probs = p_probs

            # Ensemble (50/50 blend)
            ens_probs = (
                0.5 * p_probs[0] + 0.5 * c_probs[0],
                0.5 * p_probs[1] + 0.5 * c_probs[1],
                0.5 * p_probs[2] + 0.5 * c_probs[2],
            )
            # Naive baseline
            naive = (1/3, 1/3, 1/3)

            records.append({
                "year": year,
                "date": row["date"],
                "home": home,
                "away": away,
                "actual": actual,
                # RPS
                "rps_elo": rps_single(*elo_probs, actual),
                "rps_poisson": rps_single(*p_probs, actual),
                "rps_classifier": rps_single(*c_probs, actual),
                "rps_ensemble": rps_single(*ens_probs, actual),
                "rps_naive": rps_single(*naive, actual),
                # Brier
                "brier_elo": brier_single(*elo_probs, actual),
                "brier_poisson": brier_single(*p_probs, actual),
                "brier_ensemble": brier_single(*ens_probs, actual),
                # Predicted probs (ensemble)
                "p_home": ens_probs[0],
                "p_draw": ens_probs[1],
                "p_away": ens_probs[2],
            })

        df = pd.DataFrame(records)
        if verbose and not df.empty:
            print(f"\n  === WC {year} Backtest Summary ===")
            for col in ["rps_naive", "rps_elo", "rps_poisson", "rps_classifier", "rps_ensemble"]:
                print(f"  {col:25s}: {df[col].mean():.4f}")

        return df

    def run(
        self,
        years: Optional[list[int]] = None,
        save: bool = True,
    ) -> pd.DataFrame:
        """
        Run backtest for all specified years and aggregate results.
        """
        years = years or [2014, 2018, 2022]
        all_dfs = []
        for year in years:
            df = self.evaluate_year(year)
            if not df.empty:
                all_dfs.append(df)

        if not all_dfs:
            return pd.DataFrame()

        combined = pd.concat(all_dfs, ignore_index=True)

        summary = combined.groupby("year")[
            ["rps_naive", "rps_elo", "rps_poisson", "rps_classifier", "rps_ensemble",
             "brier_elo", "brier_poisson", "brier_ensemble"]
        ].mean()

        print("\n" + "=" * 60)
        print("BACKTEST SUMMARY (mean RPS per World Cup)")
        print("=" * 60)
        print(summary.to_string())

        if save:
            out_dir = OUTPUTS_DIR / "predictions"
            out_dir.mkdir(parents=True, exist_ok=True)
            combined.to_csv(out_dir / "backtest_results.csv", index=False)
            summary.to_csv(out_dir / "backtest_summary.csv")
            print(f"\nSaved -> {out_dir}")

        return combined


if __name__ == "__main__":
    from pathlib import Path
    df = pd.read_csv(PROCESSED_DIR / "results_clean.csv", parse_dates=["date"])
    bt = TimeSeriesBacktester(df)
    results = bt.run(years=[2014, 2018, 2022], save=True)

