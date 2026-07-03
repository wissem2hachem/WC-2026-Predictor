"""
wc2026-predictor/src/data_prep.py
──────────────────────────────────
Load raw CSVs, normalize historic team names, weight tournaments,
merge shootout outcomes, and write data/processed/results_clean.csv.

All outputs are reproducible by re-running this module; the raw/
directory is never touched.
"""
from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Optional
import pandas as pd

# ── Project root (two levels up from this file) ────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
EXTERNAL_DIR = ROOT / "data" / "external"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# ── Tournament weight map ──────────────────────────────────────────────────
TOURNAMENT_WEIGHTS: dict[str, float] = {
    "FIFA World Cup": 5.0,
    "FIFA World Cup qualification": 4.0,
    "UEFA Euro": 4.0,
    "UEFA Euro qualification": 3.0,
    "Copa América": 4.0,
    "African Cup of Nations": 3.5,
    "African Cup of Nations qualification": 3.0,
    "AFC Asian Cup": 3.5,
    "AFC Asian Cup qualification": 3.0,
    "Gold Cup": 3.0,
    "CONCACAF Gold Cup": 3.0,
    "CONCACAF Nations League": 3.0,
    "UEFA Nations League": 3.5,
    "Copa América Centenario": 4.0,
    "Friendly": 1.0,
}

# ── K-factor multipliers for Elo (used by elo.py) ──────────────────────────
K_FACTORS: dict[str, float] = {
    "FIFA World Cup": 2.0,
    "FIFA World Cup qualification": 1.5,
    "UEFA Euro": 1.75,
    "Copa América": 1.75,
    "African Cup of Nations": 1.5,
    "AFC Asian Cup": 1.5,
    "UEFA Nations League": 1.5,
    "CONCACAF Nations League": 1.5,
    "Friendly": 0.5,
}


def get_tournament_weight(tournament: str) -> float:
    """Return numeric weight for a tournament name (default 2.0)."""
    return TOURNAMENT_WEIGHTS.get(tournament, 2.0)


def get_k_factor(tournament: str) -> float:
    """Return Elo K-factor multiplier for a tournament (default 1.0)."""
    return K_FACTORS.get(tournament, 1.0)


# ── Loaders ────────────────────────────────────────────────────────────────

def load_results(path: Optional[Path] = None) -> pd.DataFrame:
    """Load results.csv with correct dtypes."""
    p = path or RAW_DIR / "results.csv"
    df = pd.read_csv(p, parse_dates=["date"])
    df["home_score"] = pd.to_numeric(df["home_score"], errors="coerce")
    df["away_score"] = pd.to_numeric(df["away_score"], errors="coerce")
    df["neutral"] = df["neutral"].map(
        lambda v: v if isinstance(v, bool)
        else str(v).strip().lower() in {"true", "1", "yes"}
    )
    return df


def load_shootouts(path: Optional[Path] = None) -> pd.DataFrame:
    """Load shootouts.csv."""
    p = path or RAW_DIR / "shootouts.csv"
    df = pd.read_csv(p, parse_dates=["date"])
    return df


def load_goalscorers(path: Optional[Path] = None) -> pd.DataFrame:
    """Load goalscorers.csv."""
    p = path or RAW_DIR / "goalscorers.csv"
    df = pd.read_csv(p, parse_dates=["date"])
    df["own_goal"] = df["own_goal"].map({"TRUE": True, "FALSE": False})
    df["penalty"] = df["penalty"].map({"TRUE": True, "FALSE": False})
    return df


def load_former_names(path: Optional[Path] = None) -> pd.DataFrame:
    """Load former_names.csv."""
    p = path or RAW_DIR / "former_names.csv"
    df = pd.read_csv(p, parse_dates=["start_date", "end_date"])
    return df


def load_confederations(path: Optional[Path] = None) -> pd.DataFrame:
    """Load external/confederations.csv."""
    p = path or EXTERNAL_DIR / "confederations.csv"
    return pd.read_csv(p)


def load_wc2026_teams(path: Optional[Path] = None) -> pd.DataFrame:
    """Load external/wc2026_teams.csv."""
    p = path or EXTERNAL_DIR / "wc2026_teams.csv"
    return pd.read_csv(p)


# ── Team-name normalisation ────────────────────────────────────────────────

def build_name_map(former_names_df: pd.DataFrame) -> dict[str, str]:
    """
    Return {former_name: current_name} from former_names.csv.
    We use the current name unconditionally (ignore date ranges) because
    modern results data already uses standardised names.
    """
    name_map: dict[str, str] = {}
    for _, row in former_names_df.iterrows():
        name_map[row["former"]] = row["current"]
    return name_map


def normalize_team_names(df: pd.DataFrame, name_map: dict[str, str]) -> pd.DataFrame:
    """Replace former team names with current names in home/away columns."""
    df = df.copy()
    df["home_team"] = df["home_team"].map(lambda x: name_map.get(x, x))
    df["away_team"] = df["away_team"].map(lambda x: name_map.get(x, x))
    return df


# ── Match outcome helpers ───────────────────────────────────────────────────

def add_outcome(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add columns:
      result       : 'H' | 'D' | 'A'   (from regular/extra-time score)
      home_points  : 3 / 1 / 0
      away_points  : 0 / 1 / 3
    """
    df = df.copy()
    df["result"] = "D"
    df.loc[df["home_score"] > df["away_score"], "result"] = "H"
    df.loc[df["home_score"] < df["away_score"], "result"] = "A"
    df["home_points"] = df["result"].map({"H": 3, "D": 1, "A": 0})
    df["away_points"] = df["result"].map({"H": 0, "D": 1, "A": 3})
    return df


def merge_shootouts(results_df: pd.DataFrame, shootouts_df: pd.DataFrame) -> pd.DataFrame:
    """
    Left-join shootout data onto results.
    Adds 'shootout_winner' column (NaN if no shootout).
    For Elo purposes in knockout matches, the 'true' winner is the
    shootout winner when the score is drawn.
    """
    shootouts_slim = shootouts_df[["date", "home_team", "away_team", "winner"]].rename(
        columns={"winner": "shootout_winner"}
    )
    df = results_df.merge(
        shootouts_slim, on=["date", "home_team", "away_team"], how="left"
    )

    # elo_winner: who actually won for Elo update purposes
    # Note: 'result' column may not exist yet; compute from scores directly
    def _elo_winner(row):
        hs = row["home_score"]
        as_ = row["away_score"]
        if pd.isna(hs) or pd.isna(as_):
            return None
        if float(hs) > float(as_):
            return row["home_team"]
        elif float(hs) < float(as_):
            return row["away_team"]
        elif pd.notna(row.get("shootout_winner")):
            return row["shootout_winner"]
        return None  # genuine draw (no shootout)

    df["elo_winner"] = df.apply(_elo_winner, axis=1)
    return df


# ── Filtering ─────────────────────────────────────────────────────────────

def filter_results(
    df: pd.DataFrame,
    min_year: int = 1993,
    exclude_friendlies: bool = False,
) -> pd.DataFrame:
    """
    Filter results to a usable training window.

    Args:
        min_year: Drop matches before this year (pre-modern era noise).
        exclude_friendlies: If True, drop Friendly matches entirely.
    """
    df = df[df["date"].dt.year >= min_year].copy()
    if exclude_friendlies:
        df = df[df["tournament"] != "Friendly"]
    df = df.dropna(subset=["home_score", "away_score"])
    return df.reset_index(drop=True)


def add_tournament_weight(df: pd.DataFrame) -> pd.DataFrame:
    """Add 'tournament_weight' column."""
    df = df.copy()
    df["tournament_weight"] = df["tournament"].map(get_tournament_weight)
    return df


# ── WC 2026 match detection ────────────────────────────────────────────────

def get_wc2026_played_matches(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return all FIFA World Cup 2026 matches already recorded in results.csv.
    These form the 'live' component for Option C simulation.
    """
    mask = (
        (df["tournament"] == "FIFA World Cup") &
        (df["date"] >= pd.Timestamp("2026-06-01"))
    )
    return df[mask].copy().reset_index(drop=True)


# ── Main pipeline ──────────────────────────────────────────────────────────

def build_clean_results(
    min_year: int = 1993,
    exclude_friendlies: bool = False,
    save: bool = True,
) -> pd.DataFrame:
    """
    Full data-prep pipeline:
      1. Load raw CSVs
      2. Normalize team names
      3. Merge shootout outcomes
      4. Add outcome / weight columns
      5. Filter by min_year
      6. Save to data/processed/results_clean.csv

    Returns the cleaned DataFrame.
    """
    print("Loading raw data...")
    results = load_results()
    shootouts = load_shootouts()
    former_names = load_former_names()

    print(f"  results.csv     : {len(results):,} rows")
    print(f"  shootouts.csv   : {len(shootouts):,} rows")
    print(f"  former_names.csv: {len(former_names):,} rows")

    print("Normalizing team names...")
    name_map = build_name_map(former_names)
    results = normalize_team_names(results, name_map)

    print("Merging shootout data...")
    results = merge_shootouts(results, shootouts)

    print("Adding outcome & tournament weight...")
    results = add_outcome(results)
    results = add_tournament_weight(results)

    print(f"Filtering to year >= {min_year}...")
    clean = filter_results(results, min_year=min_year, exclude_friendlies=exclude_friendlies)
    print(f"  Rows after filter: {len(clean):,}")

    if save:
        out_path = PROCESSED_DIR / "results_clean.csv"
        clean.to_csv(out_path, index=False)
        print(f"Saved -> {out_path}")

    return clean


if __name__ == "__main__":
    df = build_clean_results()
    print("\nSample:")
    print(df.tail(5).to_string())
    wc26 = get_wc2026_played_matches(df)
    print(f"\nWC 2026 matches already recorded: {len(wc26)}")
    if len(wc26) > 0:
        print(wc26[["date", "home_team", "away_team", "home_score", "away_score"]].to_string())

