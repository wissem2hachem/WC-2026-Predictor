"""
wc2026-predictor/src/simulate.py
â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
Monte Carlo tournament simulator for WC 2026.

Option C Implementation
-----------------------
The simulator operates in two modes:

  1. PRE-TOURNAMENT (prior):
     All matches are simulated from model predictions.
     Gives the theoretical win probability before any ball is kicked.

  2. LIVE (updated):
     Matches already in results.csv (filtered to FIFA World Cup 2026)
     are treated as ground truth. Only remaining/future matches are
     simulated. This gives an updated probability reflecting the
     actual tournament state.

WC 2026 Format
--------------
  â€¢ 48 teams in 12 groups of 4
  â€¢ Top 2 from each group + 8 best 3rd-place teams â†’ 32 teams
  â€¢ Round of 32 (R32) â†’ R16 â†’ QF â†’ SF â†’ 3rd Place â†’ Final

Shootout Modeling
-----------------
  When a knockout match ends in a draw (in simulation), a penalty
  shootout winner is determined using team-specific historical win rates
  computed from shootouts.csv. Teams with no shootout history use 0.50.
"""
from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"
OUTPUTS_DIR = ROOT / "outputs"


# â”€â”€ Shootout win rate builder â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def build_shootout_rates(shootouts_df: pd.DataFrame) -> dict[str, float]:
    """
    Compute each team's historical penalty shootout win rate.
    Returns {team: win_rate_float}.  Teams not in shootouts â†’ 0.5.
    """
    wins: dict[str, int] = defaultdict(int)
    played: dict[str, int] = defaultdict(int)

    for _, row in shootouts_df.iterrows():
        home = row["home_team"]
        away = row["away_team"]
        winner = row["winner"]
        played[home] += 1
        played[away] += 1
        wins[winner] += 1

    rates: dict[str, float] = {}
    for team in played:
        rates[team] = wins[team] / played[team]

    return rates


def shootout_winner(
    team_a: str,
    team_b: str,
    rates: dict[str, float],
) -> str:
    """Randomly select shootout winner using team-specific win rates."""
    rate_a = rates.get(team_a, 0.5)
    rate_b = rates.get(team_b, 0.5)
    # Normalise so they sum to 1
    total = rate_a + rate_b
    p_a = rate_a / total if total > 0 else 0.5
    return team_a if random.random() < p_a else team_b


# â”€â”€ Single-match simulator â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def simulate_match(
    home_team: str,
    away_team: str,
    predictor,
    date,
    neutral: bool = True,
    is_knockout: bool = False,
    shootout_rates: Optional[dict[str, float]] = None,
    prob_cache: Optional[dict] = None,
) -> dict:
    """
    Simulate one match. Returns:
      {home_team, away_team, home_goals, away_goals, winner (or None for draw in group)}

    prob_cache: optional dict keyed by (home, away) -> (p_win, p_draw, p_loss).
                Pre-computing this dramatically speeds up MC simulation.
    """
    cache_key = (home_team, away_team)
    if prob_cache is not None and cache_key in prob_cache:
        p_win, p_draw, p_loss = prob_cache[cache_key]
    else:
        p_win, p_draw, p_loss = predictor.predict_wdl(
            home_team, away_team, date=date, neutral=neutral
        )

    r = random.random()
    if r < p_win:
        outcome = "H"
    elif r < p_win + p_draw:
        outcome = "D"
    else:
        outcome = "A"

    # For simplicity, generate plausible scorelines from Poisson expected goals
    try:
        xg = predictor.poisson.predict_match_goals(home_team, away_team, neutral=neutral)
        home_goals = np.random.poisson(xg["home_xg"])
        away_goals = np.random.poisson(xg["away_xg"])
        # Enforce consistency with outcome
        if outcome == "H" and home_goals <= away_goals:
            home_goals = away_goals + 1
        elif outcome == "A" and away_goals <= home_goals:
            away_goals = home_goals + 1
        elif outcome == "D":
            away_goals = home_goals
    except Exception:
        # Fallback
        if outcome == "H":
            home_goals, away_goals = 1, 0
        elif outcome == "A":
            home_goals, away_goals = 0, 1
        else:
            home_goals = away_goals = 1

    winner = None
    if outcome == "H":
        winner = home_team
    elif outcome == "A":
        winner = away_team
    elif is_knockout:
        # Resolve with shootout
        rates = shootout_rates or {}
        winner = shootout_winner(home_team, away_team, rates)

    return {
        "home_team": home_team,
        "away_team": away_team,
        "home_goals": int(home_goals),
        "away_goals": int(away_goals),
        "outcome": outcome,
        "winner": winner,
    }


# â”€â”€ Group stage â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def build_group_table(results: list[dict]) -> pd.DataFrame:
    """Build a group standings table from a list of match result dicts."""
    teams: dict[str, dict] = {}

    for r in results:
        for team in [r["home_team"], r["away_team"]]:
            if team not in teams:
                teams[team] = {"team": team, "pts": 0, "gf": 0, "ga": 0,
                               "gd": 0, "w": 0, "d": 0, "l": 0, "played": 0}

        hg, ag = r["home_goals"], r["away_goals"]
        h, a = r["home_team"], r["away_team"]

        teams[h]["gf"] += hg
        teams[h]["ga"] += ag
        teams[h]["played"] += 1
        teams[a]["gf"] += ag
        teams[a]["ga"] += hg
        teams[a]["played"] += 1

        if hg > ag:
            teams[h]["pts"] += 3
            teams[h]["w"] += 1
            teams[a]["l"] += 1
        elif hg < ag:
            teams[a]["pts"] += 3
            teams[a]["w"] += 1
            teams[h]["l"] += 1
        else:
            teams[h]["pts"] += 1
            teams[h]["d"] += 1
            teams[a]["pts"] += 1
            teams[a]["d"] += 1

    df = pd.DataFrame(list(teams.values()))
    if df.empty:
        return df
    df["gd"] = df["gf"] - df["ga"]
    df = df.sort_values(["pts", "gd", "gf"], ascending=False).reset_index(drop=True)
    df["position"] = range(1, len(df) + 1)
    return df


def simulate_group(
    group_teams: list[str],
    predictor,
    date,
    neutral: bool = True,
    fixed_results: Optional[list[dict]] = None,
    shootout_rates: Optional[dict] = None,
    prob_cache: Optional[dict] = None,
) -> pd.DataFrame:
    """
    Simulate all matches in a group of 4. If fixed_results is provided,
    use those for already-played matches and simulate the rest.
    """
    played_pairs: set[frozenset] = set()
    all_results: list[dict] = []

    if fixed_results:
        for r in fixed_results:
            all_results.append(r)
            played_pairs.add(frozenset([r["home_team"], r["away_team"]]))

    # Simulate remaining fixtures
    for i, home in enumerate(group_teams):
        for away in group_teams[i + 1:]:
            if frozenset([home, away]) in played_pairs:
                continue
            result = simulate_match(
                home, away, predictor, date,
                neutral=neutral, is_knockout=False,
                shootout_rates=shootout_rates,
                prob_cache=prob_cache,
            )
            all_results.append(result)

    return build_group_table(all_results)


def get_best_third_place_teams(
    third_place_rows: list[dict],
    n: int = 8,
) -> list[str]:
    """
    Sort 3rd-place teams by pts, gd, gf and return top n.
    """
    df = pd.DataFrame(third_place_rows)
    if df.empty:
        return []
    df = df.sort_values(["pts", "gd", "gf"], ascending=False)
    return df["team"].head(n).tolist()


# â”€â”€ Knockout stage â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def simulate_knockout_round(
    matches: list[tuple[str, str]],
    predictor,
    date,
    neutral: bool = True,
    fixed_results: Optional[dict[frozenset, dict]] = None,
    shootout_rates: Optional[dict] = None,
    prob_cache: Optional[dict] = None,
) -> list[str]:
    """
    Simulate a knockout round (list of paired matchups).
    Returns list of winners.
    """
    winners = []
    fixed_results = fixed_results or {}

    for home, away in matches:
        pair = frozenset([home, away])
        if pair in fixed_results:
            r = fixed_results[pair]
            winners.append(r["winner"])
        else:
            r = simulate_match(
                home, away, predictor, date,
                neutral=neutral, is_knockout=True,
                shootout_rates=shootout_rates,
                prob_cache=prob_cache,
            )
            winners.append(r["winner"])

    return winners


# â”€â”€ Main simulator â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

class TournamentSimulator:
    """
    Full WC 2026 Monte Carlo simulator.

    Parameters
    ----------
    bracket : dict loaded from config/wc2026_bracket.yaml
    predictor : EnsemblePredictor instance
    shootouts_df : raw shootouts DataFrame
    live_results_df : WC 2026 matches already played (Option C)
    n_simulations : number of MC iterations
    """

    def __init__(
        self,
        bracket: dict,
        predictor,
        shootouts_df: pd.DataFrame,
        live_results_df: Optional[pd.DataFrame] = None,
        n_simulations: int = 50_000,
    ) -> None:
        self.bracket = bracket
        self.predictor = predictor
        self.shootout_rates = build_shootout_rates(shootouts_df)
        self.live_results_df = live_results_df
        self.n_simulations = n_simulations
        self.sim_date = pd.Timestamp("today")

        # Parse groups from bracket
        self.groups: dict[str, list[str]] = {
            g["name"]: g["teams"] for g in bracket.get("groups", [])
        }
        self.knockout_structure = bracket.get("knockout", {})

    def _get_fixed_group_results(self, group_name: str) -> list[dict]:
        """Extract already-played matches for this group from live data."""
        if self.live_results_df is None or self.live_results_df.empty:
            return []

        group_teams = set(self.groups.get(group_name, []))
        fixed = []
        for _, row in self.live_results_df.iterrows():
            if row["home_team"] in group_teams and row["away_team"] in group_teams:
                fixed.append({
                    "home_team": row["home_team"],
                    "away_team": row["away_team"],
                    "home_goals": int(row["home_score"]),
                    "away_goals": int(row["away_score"]),
                    "outcome": row.get("result", "D"),
                    "winner": row.get("elo_winner"),
                })
        return fixed

    def _get_fixed_knockout_results(self) -> dict[frozenset, dict]:
        """Extract already-played knockout matches from config and live data."""
        fixed = {}
        for r in self.knockout_structure.get("r32", {}).get("known_results", []):
            pair = frozenset([r["home"], r["away"]])
            fixed[pair] = {
                "home_team": r["home"],
                "away_team": r["away"],
                "winner": r["winner"],
            }

        if self.live_results_df is None or self.live_results_df.empty:
            return fixed

        # Assume group stage has 3 matchdays (dates), knockout after
        # Heuristic: if teams not both in the same group, it's knockout
        group_teams: dict[str, str] = {}
        for g_name, teams in self.groups.items():
            for t in teams:
                group_teams[t] = g_name

        for _, row in self.live_results_df.iterrows():
            ht, at = row["home_team"], row["away_team"]
            # If they're not in the same group, it's a knockout match
            if group_teams.get(ht) != group_teams.get(at):
                pair = frozenset([ht, at])
                winner = row.get("elo_winner") or (ht if row.get("result") == "H" else at)
                if pd.notna(winner):
                    fixed[pair] = {
                        "home_team": ht,
                        "away_team": at,
                        "winner": winner,
                    }
        return fixed

    def _get_configured_r32_matches(self, r32_teams: list[str]) -> list[tuple[str, str]]:
        """Build R32 pairings from config, filling gaps from simulated qualifiers."""
        qualified = set(r32_teams)
        used: set[str] = set()
        matches: list[tuple[str, str]] = []
        r32_config = self.knockout_structure.get("r32", {})

        configured = [
            (r["home"], r["away"])
            for r in r32_config.get("known_results", [])
        ] + [
            (r["home"], r["away"])
            for r in r32_config.get("scheduled", [])
        ]

        for home, away in configured:
            if home in qualified and away in qualified and home not in used and away not in used:
                matches.append((home, away))
                used.update([home, away])
            if len(matches) == 16:
                return matches

        remaining = [team for team in r32_teams if team not in used]
        matches.extend(
            (remaining[i], remaining[i + 1])
            for i in range(0, len(remaining) - 1, 2)
        )
        return matches[:16]

    def _simulate_one(
        self, use_live_results: bool = True
    ) -> dict[str, dict]:
        """
        Run one full tournament simulation.
        Returns {team: {group_pos, r32, r16, qf, sf, final, winner}}.
        """
        all_teams = {t for teams in self.groups.values() for t in teams}
        stats = {
            t: {"group_pos": 0, "r32": False, "r16": False,
                "qf": False, "sf": False, "final": False, "winner": False}
            for t in all_teams
        }

        # â”€â”€ Group stage â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        advancing: list[str] = []   # Top 2 from each group
        third_place_rows: list[dict] = []

        for g_name, g_teams in self.groups.items():
            fixed = self._get_fixed_group_results(g_name) if use_live_results else []
            table = simulate_group(
                g_teams, self.predictor, self.sim_date,
                neutral=True, fixed_results=fixed,
                shootout_rates=self.shootout_rates,
                prob_cache=self._prob_cache,
            )

            if table.empty:
                continue

            for _, row in table.iterrows():
                stats[row["team"]]["group_pos"] = int(row["position"])

            advancing += table.head(2)["team"].tolist()

            # 3rd place entry
            if len(table) >= 3:
                third = table.iloc[2]
                third_place_rows.append({
                    "team": third["team"],
                    "pts": third["pts"],
                    "gd": third["gd"],
                    "gf": third["gf"],
                })

        # Best 8 third-place teams advance
        best_thirds = get_best_third_place_teams(third_place_rows, n=8)
        r32_teams = advancing + best_thirds

        for t in r32_teams:
            if t in stats:
                stats[t]["r32"] = True

        fixed_knockout = self._get_fixed_knockout_results() if use_live_results else {}

        # â”€â”€ Knockout rounds â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        def run_round(teams: list[str], stage_key: str, pairs: Optional[list[tuple[str, str]]] = None) -> list[str]:
            pairs = pairs or [(teams[i], teams[i + 1]) for i in range(0, len(teams) - 1, 2)]
            winners = simulate_knockout_round(
                pairs, self.predictor, self.sim_date,
                neutral=True, fixed_results=fixed_knockout,
                shootout_rates=self.shootout_rates,
                prob_cache=self._prob_cache,
            )
            for w in winners:
                if w in stats:
                    stats[w][stage_key] = True
            return winners

        r32_pairs = self._get_configured_r32_matches(r32_teams[:32])
        r16_teams = run_round(r32_teams[:32], "r16", pairs=r32_pairs)
        qf_teams = run_round(r16_teams, "qf")
        sf_teams = run_round(qf_teams, "sf")
        finalists = run_round(sf_teams, "final")

        if len(finalists) >= 2:
            # Simulate final
            final_result = simulate_match(
                finalists[0], finalists[1],
                self.predictor, self.sim_date,
                neutral=True, is_knockout=True,
                shootout_rates=self.shootout_rates,
                prob_cache=self._prob_cache,
            )
            champion = final_result["winner"]
            if champion in stats:
                stats[champion]["winner"] = True

        return stats

    def run(
        self,
        use_live_results: bool = True,
        seed: Optional[int] = 42,
    ) -> pd.DataFrame:
        """
        Run n_simulations Monte Carlo iterations.

        Parameters
        ----------
        use_live_results : if True, fixes already-played WC 2026 matches
        seed : random seed for reproducibility

        Returns
        -------
        DataFrame with columns: team, group_win_pct, r32_pct, r16_pct,
        qf_pct, sf_pct, final_pct, winner_pct
        """
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        n = self.n_simulations
        all_teams = list({t for teams in self.groups.values() for t in teams})
        accum: dict[str, dict[str, int]] = {
            t: {"r32": 0, "r16": 0, "qf": 0, "sf": 0, "final": 0, "winner": 0}
            for t in all_teams
        }

        # ── Pre-compute all pairwise WDL probs once ───────────────────────
        # This is the key optimisation: building feature rows is expensive;
        # we do it once for all 48×47 ordered pairs, then the MC loop is just
        # random.choices() calls — should be <1ms per simulation.
        mode_label = "live-updated" if use_live_results else "pre-tournament"
        print(f"Pre-computing pairwise probabilities for {len(all_teams)} teams...")
        self._prob_cache: dict[tuple, tuple] = {}
        from itertools import permutations
        pairs = list(permutations(all_teams, 2))
        for i, (home, away) in enumerate(pairs):
            try:
                probs = self.predictor.predict_wdl(
                    home, away, date=self.sim_date, neutral=True
                )
                self._prob_cache[(home, away)] = probs
            except Exception:
                self._prob_cache[(home, away)] = (1/3, 1/3, 1/3)
            if (i + 1) % 200 == 0:
                print(f"  {i+1}/{len(pairs)} pairs computed...", flush=True)
        print(f"  Done. {len(self._prob_cache)} matchup probabilities cached.")

        print(f"\nRunning {n:,} simulations [{mode_label}]...")

        for _ in tqdm(range(n)):
            sim = self._simulate_one(use_live_results=use_live_results)
            for team, s in sim.items():
                if team in accum:
                    for key in ["r32", "r16", "qf", "sf", "final", "winner"]:
                        if s.get(key):
                            accum[team][key] += 1

        records = []
        for team in all_teams:
            a = accum[team]
            records.append({
                "team": team,
                "r32_pct": 100 * a["r32"] / n,
                "r16_pct": 100 * a["r16"] / n,
                "qf_pct": 100 * a["qf"] / n,
                "sf_pct": 100 * a["sf"] / n,
                "final_pct": 100 * a["final"] / n,
                "winner_pct": 100 * a["winner"] / n,
            })

        df = pd.DataFrame(records).sort_values("winner_pct", ascending=False).reset_index(drop=True)

        # Save
        suffix = "live" if use_live_results else "pretournament"
        out_path = OUTPUTS_DIR / "simulation_results" / f"wc2026_sim_{suffix}.csv"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)
        print(f"Saved -> {out_path}")
        return df


# â”€â”€ Bracket loader â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def load_bracket(path: Optional[Path] = None) -> dict:
    p = path or CONFIG_DIR / "wc2026_bracket.yaml"
    with open(p) as f:
        return yaml.safe_load(f)


if __name__ == "__main__":
    from src.data_prep import (
        build_clean_results, get_wc2026_played_matches,
        load_shootouts, load_confederations
    )
    from src.elo import build_elo_engine
    from src.models.poisson_model import DixonColesModel
    from src.models.classifier_model import WDLClassifier
    from src.ensemble import EnsemblePredictor
    from src.features import get_feature_cols

    print("Loading data...")
    results = build_clean_results(save=False)
    shootouts = load_shootouts()
    wc26_played = get_wc2026_played_matches(results)
    print(f"WC 2026 matches already played: {len(wc26_played)}")

    print("Building Elo engine...")
    elo = build_elo_engine(results, save=False)

    print("Fitting Poisson model...")
    poisson = DixonColesModel()
    poisson.fit(results, min_year=2006, verbose=True)

    print("Loading bracket...")
    bracket = load_bracket()

    # Simplified ensemble (classifier not trained in this quick run)
    ensemble = EnsemblePredictor(
        poisson_model=poisson,
        classifier_model=None,
        elo_engine=elo,
        poisson_weight=1.0,
        results_df=results,
    )
    # Override predict_wdl to use only Poisson for this demo
    ensemble.predict_wdl = lambda h, a, **kw: poisson.predict_wdl(h, a, neutral=kw.get("neutral", True))

    sim = TournamentSimulator(
        bracket=bracket,
        predictor=ensemble,
        shootouts_df=shootouts,
        live_results_df=wc26_played,
        n_simulations=10_000,
    )

    # Pre-tournament
    pre = sim.run(use_live_results=False, seed=42)
    print("\n=== PRE-TOURNAMENT Top 10 ===")
    print(pre.head(10)[["team", "winner_pct", "final_pct", "sf_pct"]].to_string(index=False))

    # Live-updated
    live = sim.run(use_live_results=True, seed=42)
    print("\n=== LIVE-UPDATED Top 10 ===")
    print(live.head(10)[["team", "winner_pct", "final_pct", "sf_pct"]].to_string(index=False))

