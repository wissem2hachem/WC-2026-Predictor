"""
wc2026-predictor/src/elo.py
â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
Football Elo rating engine.

Design choices
--------------
* K-factor is scaled by tournament importance (see data_prep.K_FACTORS).
* Home advantage adds +100 Elo points to the expected score when not neutral.
* Shootout results count as a win for Elo (use elo_winner column).
* All ratings are stored per match so you can look up any team's Elo
  at any historical date (point-in-time safe, no look-ahead).

Public API
----------
  engine = EloEngine()
  engine.build_history(results_clean_df)
  engine.get_elo_at_date("Brazil", "2022-11-20")  -> float
  engine.get_current_elos()                        -> dict[team, float]
  engine.save(path)  /  EloEngine.load(path)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.data_prep import get_k_factor

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"


class EloEngine:
    """
    Incremental Elo rating system for international football.

    Parameters
    ----------
    k_base : float
        Base K-factor applied to every match.
    home_advantage : float
        Elo points added to home team's expected score when not neutral.
    start_elo : float
        Rating assigned to a team the first time it appears.
    """

    HOME_ADVANTAGE = 100.0

    def __init__(
        self,
        k_base: float = 20.0,
        home_advantage: float = 100.0,
        start_elo: float = 1500.0,
    ) -> None:
        self.k_base = k_base
        self.home_advantage = home_advantage
        self.start_elo = start_elo

        # current ratings  {team: float}
        self._ratings: dict[str, float] = {}
        # full history DataFrame (populated by build_history)
        self._history: Optional[pd.DataFrame] = None

    # â”€â”€ Internals â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    def _get_rating(self, team: str) -> float:
        return self._ratings.setdefault(team, self.start_elo)

    def _expected_score(self, rating_a: float, rating_b: float) -> float:
        """P(team_a wins) given ratings, already adjusted for home advantage."""
        return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400.0))

    def _k(self, tournament: str) -> float:
        return self.k_base * get_k_factor(tournament)

    def _actual_score(self, home_score: float, away_score: float) -> tuple[float, float]:
        """
        Return (s_home, s_away) where:
          Win  â†’ 1.0 / 0.0
          Draw â†’ 0.5 / 0.5
          Loss â†’ 0.0 / 1.0
        Note: for Elo we use the score from elo_winner when a shootout decided.
        """
        if home_score > away_score:
            return 1.0, 0.0
        elif home_score < away_score:
            return 0.0, 1.0
        else:
            return 0.5, 0.5

    def _update_single(
        self,
        home_team: str,
        away_team: str,
        home_score: float,
        away_score: float,
        tournament: str,
        neutral: bool,
        elo_winner: Optional[str] = None,
    ) -> tuple[float, float]:
        """
        Apply one Elo update. Returns (new_home_elo, new_away_elo).
        """
        r_home = self._get_rating(home_team)
        r_away = self._get_rating(away_team)

        # Apply home advantage to home expected score
        ha = 0.0 if neutral else self.home_advantage
        e_home = self._expected_score(r_home + ha, r_away)
        e_away = 1.0 - e_home

        # Actual outcome â€” use elo_winner to handle shootouts
        if elo_winner is not None and home_score == away_score:
            # Drawn on full-time, decided by penalties
            s_home = 1.0 if elo_winner == home_team else 0.0
            s_away = 1.0 - s_home
        else:
            s_home, s_away = self._actual_score(home_score, away_score)

        k = self._k(tournament)
        new_home = r_home + k * (s_home - e_home)
        new_away = r_away + k * (s_away - e_away)

        self._ratings[home_team] = new_home
        self._ratings[away_team] = new_away
        return new_home, new_away

    # â”€â”€ Public API â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    def build_history(self, df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
        """
        Process every row in df (sorted by date) and record each team's
        post-match Elo rating.

        Returns a DataFrame with columns:
          date | team | elo_before | elo_after | opponent | tournament
        """
        df = df.sort_values("date").reset_index(drop=True)
        records = []

        for _, row in df.iterrows():
            home = row["home_team"]
            away = row["away_team"]
            elo_before_home = self._get_rating(home)
            elo_before_away = self._get_rating(away)

            new_home, new_away = self._update_single(
                home_team=home,
                away_team=away,
                home_score=float(row["home_score"]),
                away_score=float(row["away_score"]),
                tournament=str(row["tournament"]),
                neutral=bool(row.get("neutral", False)),
                elo_winner=row.get("elo_winner"),
            )

            records.append({
                "date": row["date"],
                "team": home,
                "elo_before": elo_before_home,
                "elo_after": new_home,
                "opponent": away,
                "tournament": row["tournament"],
                "is_home": True,
            })
            records.append({
                "date": row["date"],
                "team": away,
                "elo_before": elo_before_away,
                "elo_after": new_away,
                "opponent": home,
                "tournament": row["tournament"],
                "is_home": False,
            })

        history = pd.DataFrame(records)
        self._history = history

        if verbose:
            print(f"Elo history built: {len(history):,} records, "
                  f"{history['team'].nunique()} teams")
            top5 = sorted(self._ratings.items(), key=lambda x: -x[1])[:5]
            print("  Current top 5:", top5)

        return history

    def get_elo_at_date(self, team: str, date) -> float:
        """
        Return team's Elo rating as it was *just before* the given date
        (point-in-time safe).
        """
        if self._history is None:
            raise RuntimeError("Call build_history() first.")
        date = pd.Timestamp(date)
        past = self._history[
            (self._history["team"] == team) & (self._history["date"] < date)
        ]
        if past.empty:
            return self.start_elo
        return float(past.iloc[-1]["elo_after"])

    def get_current_elos(self) -> dict[str, float]:
        """Return current (most recent) Elo for every team."""
        return dict(self._ratings)

    def get_rating(self, team: str) -> float:
        """Return current Elo for a single team."""
        return self._ratings.get(team, self.start_elo)

    def save_history(self, path: Optional[Path] = None) -> None:
        """Save elo_history.csv to data/processed/."""
        if self._history is None:
            raise RuntimeError("Call build_history() first.")
        p = path or PROCESSED_DIR / "elo_history.csv"
        self._history.to_csv(p, index=False)
        print(f"Saved -> {p}")

    def save_current(self, path: Optional[Path] = None) -> None:
        """Save current ratings as JSON."""
        p = path or PROCESSED_DIR / "elo_current.json"
        with open(p, "w") as f:
            json.dump(self._ratings, f, indent=2)
        print(f"Saved -> {p}")

    @classmethod
    def load_current(cls, path: Path) -> "EloEngine":
        """Load an EloEngine from a saved JSON file (current ratings only)."""
        with open(path) as f:
            ratings = json.load(f)
        engine = cls()
        engine._ratings = ratings
        return engine

    def rankings(self, min_matches: int = 10) -> pd.DataFrame:
        """
        Return a ranked DataFrame of current Elo ratings.
        Only include teams with at least min_matches played.
        """
        if self._history is None:
            return pd.DataFrame(self._ratings.items(), columns=["team", "elo"]).sort_values(
                "elo", ascending=False
            )
        match_counts = self._history["team"].value_counts()
        eligible = match_counts[match_counts >= min_matches].index
        rows = [
            {"team": t, "elo": self._ratings[t]}
            for t in eligible
            if t in self._ratings
        ]
        return (
            pd.DataFrame(rows)
            .sort_values("elo", ascending=False)
            .reset_index(drop=True)
        )


# â”€â”€ Convenience builder â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def build_elo_engine(
    results_clean_df: Optional[pd.DataFrame] = None,
    cutoff_date: Optional[str] = None,
    save: bool = True,
    **kwargs,
) -> EloEngine:
    """
    High-level helper: load results_clean.csv (or accept df), build Elo,
    optionally save history and current ratings.

    Args:
        results_clean_df: pre-loaded DataFrame; if None, loads from disk.
        cutoff_date: if set, only use matches before this date.
        save: whether to save history/current JSON.
        **kwargs: passed to EloEngine constructor.
    """
    if results_clean_df is None:
        path = PROCESSED_DIR / "results_clean.csv"
        results_clean_df = pd.read_csv(path, parse_dates=["date"])

    if cutoff_date:
        results_clean_df = results_clean_df[
            results_clean_df["date"] < pd.Timestamp(cutoff_date)
        ]

    engine = EloEngine(**kwargs)
    history = engine.build_history(results_clean_df)

    if save:
        engine.save_history()
        engine.save_current()

    return engine


if __name__ == "__main__":
    engine = build_elo_engine()
    print("\nTop 20 current Elo ratings:")
    print(engine.rankings(min_matches=10).head(20).to_string(index=False))

