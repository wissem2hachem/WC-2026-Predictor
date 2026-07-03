"""
wc2026-predictor/src/ensemble.py
â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
Combine Dixon-Coles Poisson model and XGBoost classifier into
a weighted ensemble prediction.

The ensemble weight w controls the blend:
  p_final = w * p_poisson + (1-w) * p_classifier

w is calibrated on a holdout validation set by minimising RPS.
Default: equal weighting (0.5 / 0.5).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"


class EnsemblePredictor:
    """
    Weighted blend of Dixon-Coles and XGBoost W/D/L probabilities.

    Parameters
    ----------
    poisson_model : fitted DixonColesModel
    classifier_model : fitted WDLClassifier
    poisson_weight : float in [0, 1]; weight on Poisson model.
                     (1 - poisson_weight) goes to classifier.
    elo_engine : fitted EloEngine (used to build on-the-fly feature rows)
    """

    def __init__(
        self,
        poisson_model,
        classifier_model,
        elo_engine,
        poisson_weight: float = 0.5,
        confederations_df: Optional[pd.DataFrame] = None,
        results_df: Optional[pd.DataFrame] = None,
    ) -> None:
        self.poisson = poisson_model
        self.classifier = classifier_model
        self.elo = elo_engine
        self.poisson_weight = poisson_weight
        self.conf_map: dict[str, str] = {}
        self.results_df = results_df  # needed for feature builder

        if confederations_df is not None:
            for _, r in confederations_df.iterrows():
                self.conf_map[r["team"]] = r["confederation"]

    def _build_feature_row(
        self,
        home_team: str,
        away_team: str,
        date,
        neutral: bool = True,
        tournament: str = "FIFA World Cup",
        tournament_weight: float = 5.0,
    ) -> dict:
        """Build a single feature dict for a prospective match."""
        from src.features import (
            get_rolling_form,
            get_rolling_goals,
            get_h2h_stats,
        )

        date = pd.Timestamp(date)
        df = self.results_df

        elo_home = self.elo.get_elo_at_date(home_team, date)
        elo_away = self.elo.get_elo_at_date(away_team, date)

        home_form5 = get_rolling_form(df, home_team, date, n=5) if df is not None else np.nan
        home_form10 = get_rolling_form(df, home_team, date, n=10) if df is not None else np.nan
        away_form5 = get_rolling_form(df, away_team, date, n=5) if df is not None else np.nan
        away_form10 = get_rolling_form(df, away_team, date, n=10) if df is not None else np.nan
        home_gs, home_gc = get_rolling_goals(df, home_team, date) if df is not None else (np.nan, np.nan)
        away_gs, away_gc = get_rolling_goals(df, away_team, date) if df is not None else (np.nan, np.nan)
        h2h = get_h2h_stats(df, home_team, away_team, date) if df is not None else {
            "h2h_home_win_rate": np.nan, "h2h_draw_rate": np.nan,
            "h2h_away_win_rate": np.nan, "h2h_home_goals_avg": np.nan,
            "h2h_away_goals_avg": np.nan, "h2h_matches": 0,
        }

        home_conf = self.conf_map.get(home_team, "UNK")
        away_conf = self.conf_map.get(away_team, "UNK")
        same_conf = int(home_conf == away_conf and home_conf != "UNK")

        return {
            "elo_home": elo_home,
            "elo_away": elo_away,
            "elo_diff": elo_home - elo_away,
            "home_form5": home_form5,
            "home_form10": home_form10,
            "away_form5": away_form5,
            "away_form10": away_form10,
            "form5_diff": home_form5 - away_form5 if not (np.isnan(home_form5) or np.isnan(away_form5)) else np.nan,
            "home_goals_scored_avg": home_gs,
            "home_goals_conceded_avg": home_gc,
            "away_goals_scored_avg": away_gs,
            "away_goals_conceded_avg": away_gc,
            "home_goal_diff_avg": home_gs - home_gc if not (np.isnan(home_gs) or np.isnan(home_gc)) else np.nan,
            "away_goal_diff_avg": away_gs - away_gc if not (np.isnan(away_gs) or np.isnan(away_gc)) else np.nan,
            **h2h,
            "is_neutral": int(neutral),
            "tournament_weight": tournament_weight,
            "same_confederation": same_conf,
        }

    def predict_wdl(
        self,
        home_team: str,
        away_team: str,
        date=None,
        neutral: bool = True,
        tournament: str = "FIFA World Cup",
        feature_row: Optional[dict] = None,
    ) -> tuple[float, float, float]:
        """
        Return blended (p_home_win, p_draw, p_away_win).

        Args:
            home_team, away_team: team names
            date: match date (for feature builder)
            neutral: ground neutrality
            feature_row: pre-computed feature dict (skips building)
        """
        # â”€â”€ Poisson prediction â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        try:
            pw_p, pd_p, pl_p = self.poisson.predict_wdl(home_team, away_team, neutral=neutral)
        except Exception:
            pw_p, pd_p, pl_p = 0.40, 0.25, 0.35

        # â”€â”€ Classifier prediction â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        if feature_row is None and date is not None:
            feature_row = self._build_feature_row(
                home_team, away_team, date, neutral=neutral, tournament=tournament
            )

        if feature_row is not None:
            try:
                pw_c, pd_c, pl_c = self.classifier.predict_wdl_single(feature_row)
            except Exception:
                pw_c, pd_c, pl_c = pw_p, pd_p, pl_p
        else:
            pw_c, pd_c, pl_c = pw_p, pd_p, pl_p

        # â”€â”€ Blend â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        w = self.poisson_weight
        pw = w * pw_p + (1 - w) * pw_c
        pd_ = w * pd_p + (1 - w) * pd_c
        pl = w * pl_p + (1 - w) * pl_c

        total = pw + pd_ + pl
        return pw / total, pd_ / total, pl / total

    def calibrate_weights(
        self,
        val_features: pd.DataFrame,
        val_results: pd.DataFrame,
        n_grid: int = 21,
    ) -> float:
        """
        Find the optimal Poisson weight by minimising RPS on a validation set.
        Updates self.poisson_weight in place.

        Args:
            val_features: feature DataFrame for validation matches
            val_results: DataFrame with home_team, away_team, date, result columns
        """
        from src.models.classifier_model import ranked_probability_score

        val_results = val_results.copy()
        target_map = {"H": 0, "D": 1, "A": 2}
        actuals = val_results["result"].map(target_map).values

        weights = np.linspace(0, 1, n_grid)
        best_w, best_rps = 0.5, float("inf")

        for w in weights:
            self.poisson_weight = w
            probs = []
            for idx, row in val_results.iterrows():
                fw = val_features.loc[idx].to_dict() if idx in val_features.index else None
                pw, pd_, pl = self.predict_wdl(
                    row["home_team"],
                    row["away_team"],
                    date=row["date"],
                    neutral=row.get("neutral", True),
                    feature_row=fw,
                )
                probs.append([pw, pd_, pl])

            rps = ranked_probability_score(np.array(probs), actuals)
            if rps < best_rps:
                best_rps = rps
                best_w = w

        self.poisson_weight = best_w
        print(f"Best Poisson weight: {best_w:.2f}  (RPS={best_rps:.4f})")
        return best_w

    def save_config(self, path: Optional[Path] = None) -> None:
        p = path or PROCESSED_DIR / "ensemble_config.json"
        with open(p, "w") as f:
            json.dump({"poisson_weight": self.poisson_weight}, f)
        print(f"Saved -> {p}")

