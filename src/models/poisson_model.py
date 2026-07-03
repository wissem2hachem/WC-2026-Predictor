"""
wc2026-predictor/src/models/poisson_model.py
â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
Dixon-Coles bivariate Poisson goal model.

References
----------
Dixon, M. J. & Coles, S. G. (1997). Modelling Association Football Scores
and Inefficiencies in the Football Betting Market. Applied Statistics 46(2).

Model
-----
  Î»_home = attack_home * defence_away * home_advantage * Î¼
  Î»_away = attack_away * defence_home * Î¼

  P(X=x, Y=y) = Ï„(x,y,Î»h,Î»a,Ï) * Poisson(x;Î»h) * Poisson(y;Î»a)

  where Ï„ is the Dixon-Coles correction for low scores (0-0, 1-0, 0-1, 1-1).

Fitting is done via scipy.optimize.minimize (L-BFGS-B) on the negative
log-likelihood with a time-decay weight so recent matches count more.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

ROOT = Path(__file__).resolve().parent.parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"


# â”€â”€ Dixon-Coles correction â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def _dc_correction(x: int, y: int, lh: float, la: float, rho: float) -> float:
    """
    Ï„(x, y, Î»h, Î»a, Ï) â€” correction applied only to low-scoring outcomes.
    """
    if x == 0 and y == 0:
        return 1 - lh * la * rho
    elif x == 1 and y == 0:
        return 1 + la * rho
    elif x == 0 and y == 1:
        return 1 + lh * rho
    elif x == 1 and y == 1:
        return 1 - rho
    return 1.0


def _score_prob(x: int, y: int, lh: float, la: float, rho: float) -> float:
    """Joint probability P(home=x, away=y)."""
    tau = _dc_correction(x, y, lh, la, rho)
    return tau * poisson.pmf(x, lh) * poisson.pmf(y, la)


# â”€â”€ Time-decay weight â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def _time_weight(date: pd.Timestamp, ref_date: pd.Timestamp, xi: float = 0.0018) -> float:
    """Exponential time decay: w = exp(-Î¾ * days_ago)."""
    days = (ref_date - date).days
    return np.exp(-xi * max(days, 0))


# â”€â”€ Model â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

class DixonColesModel:
    """
    Dixon-Coles bivariate Poisson model for football scores.

    Parameters
    ----------
    max_goals : int
        Maximum goals considered per team when building score matrix.
    xi : float
        Time-decay rate for match weights (0 = no decay).
    """

    def __init__(self, max_goals: int = 8, xi: float = 0.0018) -> None:
        self.max_goals = max_goals
        self.xi = xi

        # Parameters (set after fitting)
        self.teams_: list[str] = []
        self.attack_: dict[str, float] = {}
        self.defence_: dict[str, float] = {}
        self.home_adv_: float = 1.0
        self.mu_: float = 1.0
        self.rho_: float = 0.0
        self._fitted = False

    # â”€â”€ Fitting â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    def fit(
        self,
        df: pd.DataFrame,
        cutoff_date: Optional[str] = None,
        min_year: int = 2006,
        verbose: bool = True,
    ) -> "DixonColesModel":
        """
        Fit the model on results_clean_df.

        Args:
            df: results_clean DataFrame
            cutoff_date: only use matches before this date (for backtesting)
            min_year: drop data before this year (faster & more relevant)
        """
        df = df.sort_values("date").copy()
        if cutoff_date:
            df = df[df["date"] < pd.Timestamp(cutoff_date)]
        df = df[df["date"].dt.year >= min_year]
        df = df.dropna(subset=["home_score", "away_score"])

        # Drop teams with fewer than min_matches to avoid sparse-data overfitting
        min_matches = 5
        match_counts = pd.concat([
            df["home_team"].value_counts(),
            df["away_team"].value_counts()
        ]).groupby(level=0).sum()
        eligible_teams = set(match_counts[match_counts >= min_matches].index)
        df = df[df["home_team"].isin(eligible_teams) & df["away_team"].isin(eligible_teams)]

        ref_date = df["date"].max()
        df["weight"] = df["date"].apply(lambda d: _time_weight(d, ref_date, self.xi))

        teams = sorted(set(df["home_team"].tolist() + df["away_team"].tolist()))
        self.teams_ = teams
        n = len(teams)
        team_idx = {t: i for i, t in enumerate(teams)}

        # Initial parameter vector:
        # [attack_0..n-1, defence_0..n-1, log_home_adv, log_mu, rho]
        n_params = 2 * n + 3
        x0 = np.zeros(n_params)
        x0[n: 2 * n] = 0.0      # defence (log) = 0 â†’ exp = 1
        x0[2 * n] = 0.05         # log_home_adv â†’ ~1.05
        x0[2 * n + 1] = np.log(1.3)  # log_mu
        x0[2 * n + 2] = -0.1    # rho

        def neg_log_likelihood(params: np.ndarray) -> float:
            attack = np.exp(params[:n])
            defence = np.exp(params[n: 2 * n])
            home_adv = np.exp(params[2 * n])
            mu = np.exp(params[2 * n + 1])
            rho = params[2 * n + 2]

            ll = 0.0
            for _, row in df.iterrows():
                hi = team_idx[row["home_team"]]
                ai = team_idx[row["away_team"]]
                hg = int(row["home_score"])
                ag = int(row["away_score"])
                w = row["weight"]

                lh = attack[hi] * defence[ai] * home_adv * mu
                la = attack[ai] * defence[hi] * mu
                lh = max(lh, 1e-6)
                la = max(la, 1e-6)

                tau = _dc_correction(min(hg, 1), min(ag, 1), lh, la, rho)
                tau = max(tau, 1e-6)

                ll += w * (
                    np.log(tau)
                    + poisson.logpmf(hg, lh)
                    + poisson.logpmf(ag, la)
                )
            return -ll

        if verbose:
            print(f"Fitting Dixon-Coles on {len(df):,} matches, {n} teams...")

        # Pre-compute numpy arrays for speed (avoid pandas row iteration in NLL)
        home_idx_arr = df["home_team"].map(team_idx).values.astype(int)
        away_idx_arr = df["away_team"].map(team_idx).values.astype(int)
        hg_arr = df["home_score"].values.astype(float)
        ag_arr = df["away_score"].values.astype(float)
        w_arr  = df["weight"].values.astype(float)

        def neg_log_likelihood_fast(params: np.ndarray) -> float:
            attack  = np.exp(params[:n])
            defence = np.exp(params[n: 2 * n])
            home_adv = np.exp(params[2 * n])
            mu       = np.exp(params[2 * n + 1])
            rho      = params[2 * n + 2]

            lh = np.maximum(attack[home_idx_arr] * defence[away_idx_arr] * home_adv * mu, 1e-6)
            la = np.maximum(attack[away_idx_arr] * defence[home_idx_arr] * mu, 1e-6)

            # DC correction (vectorized for 0/1 scores)
            hg_c = np.minimum(hg_arr.astype(int), 1)
            ag_c = np.minimum(ag_arr.astype(int), 1)

            tau = np.ones(len(df))
            tau = np.where((hg_c == 0) & (ag_c == 0), 1 - lh * la * rho, tau)
            tau = np.where((hg_c == 1) & (ag_c == 0), 1 + la * rho, tau)
            tau = np.where((hg_c == 0) & (ag_c == 1), 1 + lh * rho, tau)
            tau = np.where((hg_c == 1) & (ag_c == 1), 1 - rho, tau)
            tau = np.maximum(tau, 1e-6)

            from scipy.stats import poisson as _poisson
            ll = w_arr * (
                np.log(tau)
                + _poisson.logpmf(hg_arr.astype(int), lh)
                + _poisson.logpmf(ag_arr.astype(int), la)
            )
            return -float(ll.sum())

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = minimize(
                neg_log_likelihood_fast,
                x0,
                method="L-BFGS-B",
                options={"maxiter": 300, "ftol": 1e-6},
            )

        if verbose:
            print(f"  Converged: {result.success} | NLL: {result.fun:.2f}")

        params = result.x
        attack = np.exp(params[:n])
        defence = np.exp(params[n: 2 * n])

        self.attack_ = {t: attack[i] for i, t in enumerate(teams)}
        self.defence_ = {t: defence[i] for i, t in enumerate(teams)}
        self.home_adv_ = float(np.exp(params[2 * n]))
        self.mu_ = float(np.exp(params[2 * n + 1]))
        self.rho_ = float(params[2 * n + 2])
        self._fitted = True
        return self

    # â”€â”€ Prediction â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    def _lambdas(
        self, home_team: str, away_team: str, neutral: bool = False
    ) -> tuple[float, float]:
        """Return (Î»_home, Î»_away)."""
        if not self._fitted:
            raise RuntimeError("Call fit() first.")

        att_h = self.attack_.get(home_team, 1.0)
        def_h = self.defence_.get(home_team, 1.0)
        att_a = self.attack_.get(away_team, 1.0)
        def_a = self.defence_.get(away_team, 1.0)

        ha = 1.0 if neutral else self.home_adv_
        lh = att_h * def_a * ha * self.mu_
        la = att_a * def_h * self.mu_
        return max(lh, 0.01), max(la, 0.01)

    def predict_score_matrix(
        self, home_team: str, away_team: str, neutral: bool = False
    ) -> np.ndarray:
        """
        Return (max_goals+1) x (max_goals+1) matrix of P(home=i, away=j).
        """
        lh, la = self._lambdas(home_team, away_team, neutral)
        mg = self.max_goals
        mat = np.zeros((mg + 1, mg + 1))
        for i in range(mg + 1):
            for j in range(mg + 1):
                mat[i, j] = _score_prob(i, j, lh, la, self.rho_)
        # Normalize (correction can make probs not sum to 1 exactly)
        total = mat.sum()
        if total > 0:
            mat /= total
        return mat

    def predict_wdl(
        self, home_team: str, away_team: str, neutral: bool = False
    ) -> tuple[float, float, float]:
        """
        Return (p_home_win, p_draw, p_away_win).
        """
        mat = self.predict_score_matrix(home_team, away_team, neutral)
        p_home = float(np.tril(mat, -1).sum())   # home_goals > away_goals
        p_away = float(np.triu(mat, 1).sum())     # away_goals > home_goals
        p_draw = float(np.trace(mat))
        total = p_home + p_draw + p_away
        return p_home / total, p_draw / total, p_away / total

    def predict_match_goals(
        self, home_team: str, away_team: str, neutral: bool = False
    ) -> dict[str, float]:
        """Return expected goals for home and away."""
        lh, la = self._lambdas(home_team, away_team, neutral)
        return {"home_xg": lh, "away_xg": la}

    # â”€â”€ Persistence â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    def save(self, path: Optional[Path] = None) -> None:
        p = path or PROCESSED_DIR / "poisson_model.json"
        data = {
            "teams": self.teams_,
            "attack": self.attack_,
            "defence": self.defence_,
            "home_adv": self.home_adv_,
            "mu": self.mu_,
            "rho": self.rho_,
            "max_goals": self.max_goals,
            "xi": self.xi,
        }
        with open(p, "w") as f:
            json.dump(data, f, indent=2)
        print(f"Saved -> {p}")

    @classmethod
    def load(cls, path: Path) -> "DixonColesModel":
        with open(path) as f:
            data = json.load(f)
        m = cls(max_goals=data["max_goals"], xi=data["xi"])
        m.teams_ = data["teams"]
        m.attack_ = data["attack"]
        m.defence_ = data["defence"]
        m.home_adv_ = data["home_adv"]
        m.mu_ = data["mu"]
        m.rho_ = data["rho"]
        m._fitted = True
        return m

    def top_attack(self, n: int = 10) -> list[tuple[str, float]]:
        return sorted(self.attack_.items(), key=lambda x: -x[1])[:n]

    def top_defence(self, n: int = 10) -> list[tuple[str, float]]:
        """Lower defence param = stronger defence."""
        return sorted(self.defence_.items(), key=lambda x: x[1])[:n]


if __name__ == "__main__":
    df = pd.read_csv(PROCESSED_DIR / "results_clean.csv", parse_dates=["date"])
    model = DixonColesModel()
    model.fit(df, min_year=2006)

    for matchup in [
        ("Brazil", "Argentina", True),
        ("France", "England", True),
        ("Spain", "Germany", True),
        ("United States", "Mexico", True),
    ]:
        h, a, n = matchup
        pw, pd_, pa = model.predict_wdl(h, a, neutral=n)
        print(f"  {h} vs {a}: W={pw:.1%}  D={pd_:.1%}  L={pa:.1%}")

    model.save()

