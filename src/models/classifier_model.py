"""
wc2026-predictor/src/models/classifier_model.py
â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
XGBoost / LightGBM multi-class classifier for W/D/L outcomes.

Target encoding
---------------
  0 â†’ Home Win
  1 â†’ Draw
  2 â†’ Away Win

The model is trained with time-based CV (no future leakage).
Hyperparameter tuning uses Optuna with an RPS (Ranked Probability Score)
objective, which is more appropriate than accuracy for ordered W/D/L.
"""
from __future__ import annotations

import json
import pickle
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"

# â”€â”€ Metrics â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def ranked_probability_score(probs: np.ndarray, actuals: np.ndarray) -> float:
    """
    Compute mean RPS over all matches.

    probs   : (n, 3) array of [p_win, p_draw, p_loss]
    actuals : (n,) int array of {0, 1, 2}
    """
    n = len(actuals)
    rps_vals = []
    for i in range(n):
        p = np.array(probs[i])
        # Cumulative predicted
        cum_p = np.cumsum(p)
        # Cumulative actual (one-hot)
        actual_oh = np.zeros(3)
        actual_oh[actuals[i]] = 1.0
        cum_a = np.cumsum(actual_oh)
        rps_vals.append(np.mean((cum_p - cum_a) ** 2))
    return float(np.mean(rps_vals))


def brier_score(probs: np.ndarray, actuals: np.ndarray) -> float:
    """Multi-class Brier score."""
    n = len(actuals)
    total = 0.0
    for i in range(n):
        p = np.array(probs[i])
        actual_oh = np.zeros(3)
        actual_oh[actuals[i]] = 1.0
        total += np.sum((p - actual_oh) ** 2)
    return total / n


# â”€â”€ Model â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

class WDLClassifier:
    """
    Gradient-boosted tree classifier for football W/D/L prediction.

    Uses XGBoost by default; falls back to LightGBM if unavailable.

    Parameters
    ----------
    backend : 'xgboost' | 'lightgbm' | 'auto'
    params : dict of model hyperparameters (if None, uses defaults)
    """

    DEFAULT_XGB_PARAMS = {
        "n_estimators": 300,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 5,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "use_label_encoder": False,
        "eval_metric": "mlogloss",
        "random_state": 42,
        "n_jobs": -1,
    }

    DEFAULT_LGB_PARAMS = {
        "n_estimators": 300,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_samples": 10,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }

    def __init__(
        self,
        backend: str = "auto",
        params: Optional[dict] = None,
        feature_cols: Optional[list[str]] = None,
    ) -> None:
        self.backend = backend
        self.params = params
        self.feature_cols = feature_cols
        self._model = None
        self._imputer = SimpleImputer(strategy="median")
        self._fitted = False

    def _make_model(self):
        backend = self.backend
        if backend == "auto":
            try:
                import xgboost  # noqa: F401
                backend = "xgboost"
            except ImportError:
                backend = "lightgbm"

        if backend == "xgboost":
            from xgboost import XGBClassifier
            p = dict(self.DEFAULT_XGB_PARAMS)
            if self.params:
                p.update(self.params)
            # Remove unused kwarg in newer versions
            p.pop("use_label_encoder", None)
            return XGBClassifier(objective="multi:softprob", num_class=3, **p)

        elif backend == "lightgbm":
            from lightgbm import LGBMClassifier
            p = dict(self.DEFAULT_LGB_PARAMS)
            if self.params:
                p.update(self.params)
            return LGBMClassifier(objective="multiclass", num_class=3, **p)

        raise ValueError(f"Unknown backend: {backend!r}")

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        eval_set: Optional[tuple] = None,
        verbose: bool = True,
    ) -> "WDLClassifier":
        """
        Fit the classifier.

        Args:
            X: feature DataFrame (uses self.feature_cols or all numeric cols)
            y: target array (0=Win, 1=Draw, 2=Loss)
            eval_set: optional (X_val, y_val) for early stopping
        """
        if self.feature_cols:
            cols = [c for c in self.feature_cols if c in X.columns]
        else:
            cols = X.select_dtypes(include=[np.number]).columns.tolist()
            # Exclude non-feature columns
            exclude = {"match_id", "target", "home_points", "away_points",
                       "home_score", "away_score", "h2h_matches"}
            cols = [c for c in cols if c not in exclude]

        self.feature_cols_ = cols
        X_arr = self._imputer.fit_transform(X[cols])

        model = self._make_model()

        fit_kwargs: dict = {}
        if eval_set is not None:
            X_val, y_val = eval_set
            X_val_arr = self._imputer.transform(X_val[cols])
            try:
                fit_kwargs["eval_set"] = [(X_val_arr, y_val)]
                fit_kwargs["verbose"] = False
            except TypeError:
                pass

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X_arr, y, **fit_kwargs)

        self._model = model
        self._fitted = True

        if verbose:
            print(f"  Trained {type(model).__name__} on {len(X):,} samples, "
                  f"{len(cols)} features.")
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return (n, 3) probability array [p_win, p_draw, p_loss]."""
        if not self._fitted:
            raise RuntimeError("Call fit() first.")
        cols = self.feature_cols_
        X_arr = self._imputer.transform(X[cols])
        return self._model.predict_proba(X_arr)

    def predict_wdl_single(
        self, feature_dict: dict
    ) -> tuple[float, float, float]:
        """
        Predict W/D/L from a single match feature dict.
        Missing features are filled with the imputer's learned medians.
        """
        if not self._fitted:
            raise RuntimeError("Call fit() first.")
        row = pd.DataFrame([feature_dict])
        for col in self.feature_cols_:
            if col not in row.columns:
                row[col] = np.nan
        probs = self.predict_proba(row)
        return float(probs[0, 0]), float(probs[0, 1]), float(probs[0, 2])

    def feature_importance(self) -> pd.DataFrame:
        """Return a DataFrame of feature importances."""
        if not self._fitted:
            raise RuntimeError("Call fit() first.")
        try:
            imp = self._model.feature_importances_
        except AttributeError:
            return pd.DataFrame()
        return (
            pd.DataFrame({"feature": self.feature_cols_, "importance": imp})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

    def save(self, path: Optional[Path] = None) -> None:
        p = path or PROCESSED_DIR / "classifier_model.pkl"
        with open(p, "wb") as f:
            pickle.dump(self, f)
        print(f"Saved -> {p}")

    @classmethod
    def load(cls, path: Path) -> "WDLClassifier":
        with open(path, "rb") as f:
            return pickle.load(f)


# â”€â”€ Optuna hyperparameter tuning â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def tune_hyperparams(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    n_trials: int = 50,
    backend: str = "auto",
) -> dict:
    """
    Use Optuna to minimise RPS on validation set.
    Returns the best hyperparameter dict.
    """
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    from src.features import get_feature_cols
    cols = get_feature_cols()

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 1.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 2.0, log=True),
        }
        clf = WDLClassifier(backend=backend, params=params, feature_cols=cols)
        clf.fit(X_train, y_train, verbose=False)
        probs = clf.predict_proba(X_val)
        return ranked_probability_score(probs, y_val)

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    print(f"Best RPS: {study.best_value:.4f}")
    return study.best_params


# â”€â”€ Time-based train/test split â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def time_split(
    features_df: pd.DataFrame,
    train_end: str,
    val_end: Optional[str] = None,
) -> tuple:
    """
    Split feature DataFrame by date.
    Returns (X_train, y_train, X_val, y_val) or (X_train, y_train) if no val_end.
    """
    from src.features import get_feature_cols
    cols = get_feature_cols()

    df = features_df.sort_values("date")
    train = df[df["date"] < pd.Timestamp(train_end)]
    X_train = train[cols]
    y_train = train["target"].values

    if val_end:
        val = df[(df["date"] >= pd.Timestamp(train_end)) &
                 (df["date"] < pd.Timestamp(val_end))]
        X_val = val[cols]
        y_val = val["target"].values
        return X_train, y_train, X_val, y_val

    return X_train, y_train


if __name__ == "__main__":
    from src.features import get_feature_cols
    features = pd.read_csv(PROCESSED_DIR / "team_features.csv", parse_dates=["date"])
    X_train, y_train, X_val, y_val = time_split(features, "2022-11-01", "2023-12-31")
    print(f"Train: {len(X_train):,}  Val: {len(X_val):,}")

    clf = WDLClassifier(feature_cols=get_feature_cols())
    clf.fit(X_train, y_train, eval_set=(X_val, y_val))

    probs = clf.predict_proba(X_val)
    rps = ranked_probability_score(probs, y_val)
    bs = brier_score(probs, y_val)
    print(f"Val RPS: {rps:.4f}   Brier: {bs:.4f}")

    print("\nTop features:")
    print(clf.feature_importance().head(10).to_string(index=False))
    clf.save()

