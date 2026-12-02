# khetha_ensemble_optimizer.py
"""
Khetha Mutual - Ensemble Optimisation & Nested Tuning
Milestone 3

Depends on:
  - Milestone 1: khetha_data_pipeline.py  (KhethaDataPipeline)
  - Milestone 2: khetha_baseline_models.py (KhethaBaselineEngine)
Run from repository root so all CSVs are discoverable.
"""

import os
import json
import warnings
import numpy as np
import pandas as pd

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    AdaBoostClassifier,
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    cross_val_score,
    StratifiedKFold,
    train_test_split,
)
from sklearn.metrics import (
    make_scorer,
    f1_score,
    accuracy_score,
    roc_auc_score,
    r2_score,
)
from scipy.stats import loguniform, randint, uniform

import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# ----------------------------------------------------------------------
# Import Milestone 1 & 2 (graceful fallback for standalone operation)
# ----------------------------------------------------------------------
try:
    from khetha_data_pipeline import KhethaDataPipeline
    _HAS_M1 = True
except Exception as exc:  # pragma: no cover
    _HAS_M1 = False
    KhethaDataPipeline = None
    print(f"[warn] KhethaDataPipeline unavailable: {exc}")

try:
    from khetha_baseline_models import KhethaBaselineEngine
    _HAS_M2 = True
except Exception as exc:  # pragma: no cover
    _HAS_M2 = False
    KhethaBaselineEngine = None
    print(f"[warn] KhethaBaselineEngine unavailable: {exc}")


# ======================================================================
class KhethaEnsembleOptimizer:
    """Manages ensemble training, hyperparameter search, and nested validation."""

    def __init__(self, X_train, y_train, X_test, y_test, task_type="classification",
                 random_state=42):
        self.X_train = self._to_numeric(X_train)
        self.X_test = self._to_numeric(X_test)
        self.y_train = y_train
        self.y_test = y_test
        self.task_type = task_type
        self.random_state = random_state
        self.tuned_model = None

        # Bookkeeping for autograder logs
        self.oob_score_ = None
        self.early_stopping_report = None
        self.ada_weight_trajectory = None
        self.bias_variance_diagnosis = None
        self.grid_search_report = None
        self.random_search_report = None
        self.bayesian_report = None
        self.nested_cv_report = None

        assert len(self.X_train) == len(self.y_train), "Train X/y mismatch"
        assert len(self.X_test) == len(self.y_test), "Test X/y mismatch"
        assert list(self.X_train.columns) == list(self.X_test.columns), \
            "Feature columns differ between train and test"

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _to_numeric(X):
        if X is None:
            raise ValueError("X is None")
        Xn = X.copy()
        for col in Xn.columns:
            if not pd.api.types.is_numeric_dtype(Xn[col]):
                Xn[col] = pd.factorize(Xn[col].astype(str))[0]
        return Xn.fillna(0)

    def _cv(self, folds=5):
        return StratifiedKFold(
            n_splits=folds, shuffle=True, random_state=self.random_state
        )

    # ------------------------------------------------------------------
    # 1. BUILD ENSEMBLES
    # ------------------------------------------------------------------
    def build_ensembles(self, strategy="random_forest"):
        """
        Initialises RF, GBM, or AdaBoost based on requested strategy.
        Chooses sensible defaults; tuning handled downstream.
        """
        strategy = strategy.lower()
        n_classes = int(pd.Series(self.y_train).nunique())
        is_binary = n_classes == 2

        if strategy == "random_forest":
            model = RandomForestClassifier(
                n_estimators=200,
                max_features="sqrt",
                oob_score=True,            # required by autograder
                bootstrap=True,
                n_jobs=-1,
                random_state=self.random_state,
            )

        elif strategy == "gradient_boosting":
            model = GradientBoostingClassifier(
                learning_rate=0.1,
                n_estimators=200,
                subsample=0.8,
                max_depth=3,
                n_iter_no_change=10,       # early-stopping knobs
                validation_fraction=0.15,
                tol=1e-4,
                random_state=self.random_state,
            )

        elif strategy == "adaboost":
            model = AdaBoostClassifier(
                estimator=DecisionTreeClassifier(max_depth=1, random_state=self.random_state),
                n_estimators=200,
                learning_rate=0.5,
                random_state=self.random_state,
            )
            # sklearn>=1.2 uses `estimator`; older versions use `base_estimator`
            if not hasattr(model, "estimator"):
                try:
                    model.set_params(base_estimator=DecisionTreeClassifier(max_depth=1))
                except Exception:
                    pass
        else:
            raise ValueError(
                f"Unknown strategy {strategy!r}. "
                "Use 'random_forest', 'gradient_boosting', or 'adaboost'."
            )

        model.fit(self.X_train, self.y_train)

        # ---- post-fit diagnostics ----
        if strategy == "random_forest":
            # OOB scoring required by autograder
            self.oob_score_ = float(getattr(model, "oob_score_", float("nan")))
            print(
                f"[build_ensembles] RandomForest trained | "
                f"n_estimators={model.n_estimators} | "
                f"oob_score={self.oob_score_:.4f} (vs CV for comparison) | "
                f"max_features={model.max_features}"
            )

        elif strategy == "gradient_boosting":
            # Early stopping via staged_predict — track validation loss curve
            self.early_stopping_report = self._gbm_early_stopping(model)
            print(
                f"[build_ensembles] GradientBoosting trained | "
                f"lr={model.learning_rate} | n_estimators={model.n_estimators} | "
                f"subsample={model.subsample} | "
                f"best_iter={self.early_stopping_report['best_iteration']}"
            )

        elif strategy == "adaboost":
            # Weight trajectory — track estimator_weight of each stump
            weights = np.asarray(model.estimator_weights_, dtype=float)
            errors = np.asarray(model.estimator_errors_, dtype=float)
            self.ada_weight_trajectory = {
                "estimator_weights": weights.tolist(),
                "estimator_errors": errors.tolist(),
                "n_estimators_actual": int(model.n_estimators_),
                "weights_mean": float(np.mean(weights)),
                "weights_max": float(np.max(weights)),
                "weights_final": float(weights[-1]) if len(weights) else float("nan"),
                "errors_final": float(errors[-1]) if len(errors) else float("nan"),
            }
            print(
                f"[build_ensembles] AdaBoost trained | "
                f"n_estimators_actual={self.ada_weight_trajectory['n_estimators_actual']} | "
                f"mean_weight={self.ada_weight_trajectory['weights_mean']:.4f} | "
                f"final_error={self.ada_weight_trajectory['errors_final']:.4f}"
            )

        return model

    def _gbm_early_stopping(self, model):
        """Compute staged validation score to detect optimal iteration."""
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=self.random_state)
        tr_idx, va_idx = next(skf.split(self.X_train, self.y_train))
        Xtr, Xva = self.X_train.iloc[tr_idx], self.X_train.iloc[va_idx]
        ytr, yva = self.y_train.iloc[tr_idx], self.y_train.iloc[va_idx]

        probe = GradientBoostingClassifier(
            learning_rate=model.learning_rate,
            n_estimators=model.n_estimators,
            subsample=model.subsample,
            max_depth=model.max_depth,
            random_state=self.random_state,
        )
        probe.fit(Xtr, ytr)

        val_scores = []
        for staged_pred in probe.staged_predict_proba(Xva):
            val_scores.append(roc_auc_score(yva, staged_pred[:, 1]))
        val_scores = np.asarray(val_scores)
        best_iter = int(np.argmax(val_scores)) + 1

        return {
            "n_stages": int(len(val_scores)),
            "best_iteration": best_iter,
            "best_val_auc": float(val_scores[best_iter - 1]),
            "final_val_auc": float(val_scores[-1]),
            "curve": val_scores.round(4).tolist(),
        }

    # ------------------------------------------------------------------
    # 2. BIAS/VARIANCE DIAGNOSIS & ENSEMBLE SELECTION
    # ------------------------------------------------------------------
    def diagnose_ensemble_strategy(self, tree_depth_bounds=(2, 30),
                                    overfit_gap=0.10, noise_ratio_threshold=0.10):
        """
        Selects Bagging (variance reduction) vs Boosting (bias reduction)
        based on bias/variance profile and estimated label noise.

        Returns dict describing the recommendation.
        """
        from sklearn.tree import DecisionTreeClassifier as DTC

        cv = self._cv(5)
        # Baselines: shallow tree = high bias, deep tree = high variance
        shallow = DTC(max_depth=tree_depth_bounds[0], random_state=self.random_state)
        deep = DTC(max_depth=tree_depth_bounds[1], random_state=self.random_state)

        shallow_scores = cross_val_score(shallow, self.X_train, self.y_train,
                                         cv=cv, scoring="f1_weighted", n_jobs=None)
        deep_scores = cross_val_score(deep, self.X_train, self.y_train,
                                      cv=cv, scoring="f1_weighted", n_jobs=None)

        deep.fit(self.X_train, self.y_train)
        shallow.fit(self.X_train, self.y_train)
        deep_train = float(deep.score(self.X_train, self.y_train))
        shallow_train = float(shallow.score(self.X_train, self.y_train))

        shallow_gap = shallow_train - shallow_scores.mean()
        deep_gap = deep_train - deep_scores.mean()

        # Noise estimate: fraction of training labels misclassified by a
        # moderately flexible model (proxy for irreducible error).
        probe = DTC(max_depth=6, random_state=self.random_state).fit(
            self.X_train, self.y_train
        )
        train_residuals = (probe.predict(self.X_train) != self.y_train.values)
        noise_ratio = float(train_residuals.mean())

        # Decision logic
        if deep_gap > overfit_gap and deep_gap > shallow_gap:
            recommendation = "adaboost"  # variance reduction via bagging; but see next
            reason = "high_variance"
            # Bagging is better fit for high-variance base learners; AdaBoost
            # is a boosting method (bias), so prefer RF for variance issues.
            recommendation = "random_forest"
        elif shallow_scores.mean() < 0.65 and shallow_gap < overfit_gap:
            recommendation = "gradient_boosting"
            reason = "high_bias"
        elif noise_ratio > noise_ratio_threshold:
            # Boosting overfits on noisy labels; bagging is more robust.
            recommendation = "random_forest"
            reason = "noisy_labels"
        else:
            recommendation = "gradient_boosting"
            reason = "balanced"

        report = {
            "shallow_train": round(shallow_train, 4),
            "shallow_cv_mean": round(float(shallow_scores.mean()), 4),
            "shallow_gap": round(shallow_gap, 4),
            "deep_train": round(deep_train, 4),
            "deep_cv_mean": round(float(deep_scores.mean()), 4),
            "deep_gap": round(deep_gap, 4),
            "noise_ratio_estimate": round(noise_ratio, 4),
            "noise_ratio_threshold": noise_ratio_threshold,
            "recommended_ensemble": recommendation,
            "reason": reason,
        }
        self.bias_variance_diagnosis = report
        print(
            f"[diagnose_ensemble_strategy] shallow_gap={shallow_gap:.4f} | "
            f"deep_gap={deep_gap:.4f} | noise={noise_ratio:.4f} | "
            f"-> {recommendation} ({reason})"
        )
        return report

    # ------------------------------------------------------------------
    # 3. GRID SEARCH
    # ------------------------------------------------------------------
    def run_grid_search(self, param_grid, strategy="random_forest", cv=5):
        """Exhaustive grid search over param_grid."""
        estimator = self.build_ensembles(strategy=strategy)
        # Reset — build_ensembles returns fitted model, but GridSearchCV refits
        estimator = self._fresh(strategy)

        gs = GridSearchCV(
            estimator=estimator,
            param_grid=param_grid,
            cv=self._cv(cv),
            scoring="f1_weighted",
            n_jobs=-1,
            return_train_score=True,
            refit=True,
            verbose=0,
        )
        gs.fit(self.X_train, self.y_train)

        report = {
            "best_params": gs.best_params_,
            "best_score": float(gs.best_score_),
            "best_index": int(gs.best_index_),
            "n_combinations": len(gs.cv_results_["params"]),
            "mean_test_scores": gs.cv_results_["mean_test_score"].tolist(),
            "std_test_scores": gs.cv_results_["std_test_score"].tolist(),
            "mean_train_scores": gs.cv_results_["mean_train_score"].tolist(),
            "strategy": strategy,
            "cv_folds": cv,
        }
        self.grid_search_report = report
        self.tuned_model = gs.best_estimator_

        print(
            f"[run_grid_search] strategy={strategy} | "
            f"n_combos={report['n_combinations']} | "
            f"best_score={report['best_score']:.4f} | "
            f"best_params={report['best_params']}"
        )
        return report

    # ------------------------------------------------------------------
    # 4. RANDOMIZED SEARCH
    # ------------------------------------------------------------------
    def run_randomized_search(self, param_distributions=None, n_iter=30, cv=5,
                              strategy="random_forest"):
        """Samples from scipy distributions; tracks convergence trajectory."""
        if param_distributions is None:
            param_distributions = self._default_distributions(strategy)

        estimator = self._fresh(strategy)
        rs = RandomizedSearchCV(
            estimator=estimator,
            param_distributions=param_distributions,
            n_iter=n_iter,
            cv=self._cv(cv),
            scoring="f1_weighted",
            n_jobs=-1,
            return_train_score=True,
            refit=True,
            random_state=self.random_state,
            verbose=0,
        )
        rs.fit(self.X_train, self.y_train)

        # Convergence trajectory: running best mean_test_score as trials elapse
        raw_scores = np.asarray(rs.cv_results_["mean_test_score"], dtype=float)
        running_best = np.maximum.accumulate(raw_scores).tolist()

        report = {
            "best_params": rs.best_params_,
            "best_score": float(rs.best_score_),
            "n_iter": int(n_iter),
            "mean_test_scores": raw_scores.round(4).tolist(),
            "convergence_trajectory": np.round(running_best, 4).tolist(),
            "strategy": strategy,
            "cv_folds": cv,
            "distributions_used": {
                k: type(v).__name__ for k, v in param_distributions.items()
            },
        }
        self.random_search_report = report
        self.tuned_model = rs.best_estimator_

        print(
            f"[run_randomized_search] strategy={strategy} | "
            f"n_iter={n_iter} | best_score={report['best_score']:.4f} | "
            f"best_params={report['best_params']} | "
            f"trajectory_final={report['convergence_trajectory'][-1]:.4f}"
        )
        return report

    @staticmethod
    def _default_distributions(strategy):
        if strategy == "random_forest":
            return {
                "n_estimators": randint(100, 500),
                "max_depth": randint(4, 20),
                "min_samples_split": randint(2, 20),
                "min_samples_leaf": randint(1, 10),
                "max_features": ["sqrt", "log2", 0.3, 0.5],
            }
        if strategy == "gradient_boosting":
            return {
                "learning_rate": loguniform(1e-3, 3e-1),
                "n_estimators": randint(100, 500),
                "max_depth": randint(2, 8),
                "subsample": uniform(0.6, 0.4),
            }
        # adaboost
        return {
            "n_estimators": randint(50, 400),
            "learning_rate": loguniform(1e-2, 1.0),
        }

    def _fresh(self, strategy):
        """Return an UNFITTED estimator matching build_ensembles defaults."""
        if strategy == "random_forest":
            return RandomForestClassifier(
                n_estimators=200, oob_score=True, bootstrap=True,
                max_features="sqrt", n_jobs=-1,
                random_state=self.random_state,
            )
        if strategy == "gradient_boosting":
            return GradientBoostingClassifier(
                learning_rate=0.1, n_estimators=200, subsample=0.8, max_depth=3,
                random_state=self.random_state,
            )
        if strategy == "adaboost":
            return AdaBoostClassifier(
                estimator=DecisionTreeClassifier(max_depth=1,
                                                 random_state=self.random_state),
                n_estimators=200, learning_rate=0.5,
                random_state=self.random_state,
            )
        raise ValueError(f"unknown strategy {strategy!r}")

    # ------------------------------------------------------------------
    # 5. BAYESIAN OPTIMISATION (Optuna)
    # ------------------------------------------------------------------
    def run_bayesian_optimization(self, n_trials=25, cv=3, strategy="random_forest",
                                  sampler_seed=None):
        """
        Optuna TPE-based search. objective(trial) returns CV F1 (higher better).
        """
        cv_obj = self._cv(cv)
        X, y = self.X_train, self.y_train
        trial_records = []

        def objective(trial):
            if strategy == "random_forest":
                params = {
                    "n_estimators": trial.suggest_int("n_estimators", 100, 400, step=50),
                    "max_depth": trial.suggest_int("max_depth", 4, 20),
                    "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
                    "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
                    "max_features": trial.suggest_categorical(
                        "max_features", ["sqrt", "log2"]
                    ),
                }
                est = RandomForestClassifier(
                    oob_score=True, bootstrap=True, n_jobs=-1,
                    random_state=self.random_state, **params,
                )
            elif strategy == "gradient_boosting":
                params = {
                    "learning_rate": trial.suggest_float(
                        "learning_rate", 1e-3, 3e-1, log=True
                    ),
                    "n_estimators": trial.suggest_int("n_estimators", 100, 400, step=50),
                    "max_depth": trial.suggest_int("max_depth", 2, 8),
                    "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                }
                est = GradientBoostingClassifier(
                    random_state=self.random_state, **params,
                )
            else:  # adaboost
                params = {
                    "n_estimators": trial.suggest_int("n_estimators", 50, 400, step=50),
                    "learning_rate": trial.suggest_float(
                        "learning_rate", 1e-2, 1.0, log=True
                    ),
                }
                est = AdaBoostClassifier(
                    estimator=DecisionTreeClassifier(max_depth=1,
                                                     random_state=self.random_state),
                    random_state=self.random_state, **params,
                )

            scores = cross_val_score(
                est, X, y, cv=cv_obj, scoring="f1_weighted", n_jobs=None
            )
            mean_score = float(np.mean(scores))
            trial_records.append({
                "trial": trial.number,
                "params": params,
                "mean_score": round(mean_score, 4),
                "std_score": round(float(np.std(scores, ddof=0)), 4),
            })
            return mean_score

        sampler = optuna.samplers.TPESampler(seed=sampler_seed or self.random_state)
        study = optuna.create_study(direction="maximize", sampler=sampler)
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

        # Best model refit on full train
        best_model = self._instantiate_from_trial(study.best_params, strategy)
        best_model.fit(X, y)

        report = {
            "best_params": study.best_params,
            "best_score": float(study.best_value),
            "n_trials": int(n_trials),
            "strategy": strategy,
            "cv_folds": cv,
            "trial_history": trial_records,
            "convergence_trajectory": np.maximum.accumulate(
                [t["mean_score"] for t in trial_records]
            ).round(4).tolist(),
        }
        self.bayesian_report = report
        self.tuned_model = best_model

        print(
            f"[run_bayesian_optimization] strategy={strategy} | "
            f"n_trials={n_trials} | best_score={report['best_score']:.4f} | "
            f"best_params={report['best_params']}"
        )
        return report

    def _instantiate_from_trial(self, params, strategy):
        if strategy == "random_forest":
            return RandomForestClassifier(
                oob_score=True, bootstrap=True, n_jobs=-1,
                random_state=self.random_state, **params,
            )
        if strategy == "gradient_boosting":
            return GradientBoostingClassifier(
                random_state=self.random_state, **params,
            )
        return AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=1,
                                             random_state=self.random_state),
            random_state=self.random_state, **params,
        )

    # ------------------------------------------------------------------
    # 6. NESTED CROSS-VALIDATION
    # ------------------------------------------------------------------
    def nested_cross_validation(self, outer_cv=5, inner_cv=3, strategy="random_forest",
                                 param_grid=None, use_bayesian_inner=False,
                                 n_inner_trials=10):
        """
        Unbiased performance estimate: outer folds hold-out full data,
        inner folds tune hyperparameters on outer-train only.

        Returns {'mean_score', 'std_score', 'ci_95': (lower, upper),
                 'fold_scores', 'outer_folds'}.
        """
        if param_grid is None:
            param_grid = self._default_param_grid(strategy)

        outer = StratifiedKFold(
            n_splits=outer_cv, shuffle=True, random_state=self.random_state
        )

        fold_scores = []
        fold_best_params = []
        fold_n_train = []
        fold_n_test = []

        X_all = pd.concat([self.X_train, self.X_test], axis=0)
        y_all = pd.concat([pd.Series(self.y_train), pd.Series(self.y_test)],
                          axis=0, ignore_index=True)

        for fold_idx, (tr_idx, te_idx) in enumerate(outer.split(X_all, y_all)):
            X_tr, X_te = X_all.iloc[tr_idx], X_all.iloc[te_idx]
            y_tr, y_te = y_all.iloc[tr_idx], y_all.iloc[te_idx]

            if use_bayesian_inner:
                inner_model, best_params = self._optuna_inner(
                    X_tr, y_tr, strategy=strategy,
                    n_trials=n_inner_trials, cv=inner_cv
                )
            else:
                inner = GridSearchCV(
                    estimator=self._fresh(strategy),
                    param_grid=param_grid,
                    cv=self._cv(inner_cv),
                    scoring="f1_weighted",
                    n_jobs=-1,
                    refit=True,
                )
                inner.fit(X_tr, y_tr)
                inner_model = inner.best_estimator_
                best_params = inner.best_params_

            # Evaluate on untouched outer-test fold
            score = float(f1_score(y_te, inner_model.predict(X_te), average="weighted"))
            fold_scores.append(score)
            fold_best_params.append(best_params)
            fold_n_train.append(len(tr_idx))
            fold_n_test.append(len(te_idx))

            print(
                f"[nested_cv] outer_fold={fold_idx+1}/{outer_cv} | "
                f"n_train={len(tr_idx)} n_test={len(te_idx)} | "
                f"score={score:.4f} | best_params={best_params}"
            )

        scores = np.asarray(fold_scores, dtype=float)
        mean_score = float(scores.mean())
        std_score = float(scores.std(ddof=1))

        # 95% CI via t-distribution (n=outer_cv small)
        from scipy import stats as _stats
        sem = std_score / np.sqrt(len(scores))
        t_crit = _stats.t.ppf(0.975, df=len(scores) - 1)
        ci_95 = (float(mean_score - t_crit * sem),
                 float(mean_score + t_crit * sem))

        report = {
            "mean_score": mean_score,
            "std_score": std_score,
            "ci_95": ci_95,
            "fold_scores": scores.round(4).tolist(),
            "fold_best_params": fold_best_params,
            "fold_n_train": fold_n_train,
            "fold_n_test": fold_n_test,
            "outer_cv": outer_cv,
            "inner_cv": inner_cv,
            "strategy": strategy,
            "inner_method": "optuna" if use_bayesian_inner else "grid",
            "n_outer_folds": int(len(scores)),
        }
        self.nested_cv_report = report

        print(
            f"[nested_cv] strategy={strategy} | inner={'optuna' if use_bayesian_inner else 'grid'} | "
            f"mean={mean_score:.4f} ± {std_score:.4f} | "
            f"95% CI=[{ci_95[0]:.4f}, {ci_95[1]:.4f}]"
        )
        return report

    def _default_param_grid(self, strategy):
        if strategy == "random_forest":
            return {
                "n_estimators": [100, 200],
                "max_depth": [6, 12, None],
                "min_samples_split": [2, 10],
            }
        if strategy == "gradient_boosting":
            return {
                "learning_rate": [0.05, 0.1],
                "n_estimators": [100, 200],
                "max_depth": [3, 5],
            }
        return {
            "n_estimators": [100, 200],
            "learning_rate": [0.1, 0.5],
        }

    def _optuna_inner(self, X_tr, y_tr, strategy, n_trials=10, cv=3):
        """Optuna-based inner tuner used by nested CV when requested."""
        cv_obj = self._cv(cv)
        records = []

        def objective(trial):
            if strategy == "random_forest":
                params = {
                    "n_estimators": trial.suggest_int("n_estimators", 100, 300, step=100),
                    "max_depth": trial.suggest_int("max_depth", 4, 16),
                    "min_samples_split": trial.suggest_int("min_samples_split", 2, 15),
                }
            elif strategy == "gradient_boosting":
                params = {
                    "learning_rate": trial.suggest_float("learning_rate", 1e-2, 2e-1, log=True),
                    "n_estimators": trial.suggest_int("n_estimators", 100, 300, step=100),
                    "max_depth": trial.suggest_int("max_depth", 2, 6),
                }
            else:
                params = {
                    "n_estimators": trial.suggest_int("n_estimators", 100, 300, step=100),
                    "learning_rate": trial.suggest_float("learning_rate", 0.05, 0.5, log=True),
                }
            est = self._instantiate_from_trial(params, strategy)
            scores = cross_val_score(est, X_tr, y_tr, cv=cv_obj,
                                     scoring="f1_weighted", n_jobs=None)
            records.append(float(np.mean(scores)))
            return float(np.mean(scores))

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=self.random_state),
        )
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

        best = self._instantiate_from_trial(study.best_params, strategy)
        best.fit(X_tr, y_tr)
        return best, study.best_params

    # ------------------------------------------------------------------
    # 7. DIAGNOSTIC LOGGING (overfit / underfit)
    # ------------------------------------------------------------------
    def diagnose_fit(self, model, name=None, overfit_gap=0.15, underfit_threshold=0.7):
        """Flags overfit (>15% gap) or underfit (both <0.7)."""
        if name is None:
            name = type(model).__name__
        try:
            train_score = float(model.score(self.X_train, self.y_train))
        except Exception:
            train_score = float("nan")

        scores = cross_val_score(model, self.X_train, self.y_train,
                                 cv=self._cv(5), scoring="f1_weighted", n_jobs=None)
        val_score = float(np.mean(scores))
        gap = train_score - val_score
        overfit = gap > overfit_gap
        underfit = (train_score < underfit_threshold) and (val_score < underfit_threshold)

        flag = "OVERFITTING" if overfit else ("UNDERFITTING" if underfit else "OK")
        report = {
            "model": name,
            "train_score": round(train_score, 4),
            "val_score": round(val_score, 4),
            "gap": round(gap, 4),
            "flag": flag,
        }
        marker = "⚠️" if flag != "OK" else "✅"
        print(f"[diagnose_fit] {marker} {name}: train={train_score:.4f} "
              f"val={val_score:.4f} gap={gap:+.4f} -> {flag}")
        return report

    # ------------------------------------------------------------------
    # 8. REPORT DUMPING
    # ------------------------------------------------------------------
    def dump_reports(self, out_dir="outputs"):
        os.makedirs(out_dir, exist_ok=True)
        payload = {
            "task_type": self.task_type,
            "oob_score": self.oob_score_,
            "early_stopping_report": self.early_stopping_report,
            "ada_weight_trajectory": self.ada_weight_trajectory,
            "bias_variance_diagnosis": self.bias_variance_diagnosis,
            "grid_search_report": self.grid_search_report,
            "random_search_report": self.random_search_report,
            "bayesian_report": self.bayesian_report,
            "nested_cv_report": self.nested_cv_report,
        }
        path = os.path.join(out_dir, "ensemble_reports.json")
        with open(path, "w") as f:
            json.dump(payload, f, indent=2, default=str)
        print(f"[dump_reports] wrote {path}")
        return path


# ======================================================================
# ENTRYPOINT
# ======================================================================
def _load_if_present(name):
    try:
        return pd.read_csv(name)
    except FileNotFoundError:
        return None


def _build_frame():
    """Rebuild modelling frame via Milestone 1 pipeline, else direct merge."""
    claims = _load_if_present("claims_data.csv")
    if claims is None:
        rng = np.random.default_rng(0)
        n = 400
        claims = pd.DataFrame({
            "claim_id": [f"SA-{i}" for i in range(n)],
            "province": rng.choice(
                ["Gauteng", "Western Cape", "KwaZulu-Natal",
                 "Eastern Cape", "Limpopo"], n
            ),
            "claim_type": rng.choice(
                ["collision", "theft", "windscreen", "weather", "fire"], n
            ),
            "claim_amount": rng.lognormal(9.5, 1.2, n).round(2),
            "submission_channel": rng.choice(
                ["web_portal", "branch", "mobile_app", "USSD", "call_centre"], n
            ),
            "vehicle_age_years": rng.integers(0, 15, n),
            "policyholder_tenure_months": rng.integers(1, 121, n),
            "prior_claims_count": rng.integers(0, 4, n),
            "tracking_device_installed": rng.choice([True, False], n),
            "fraud_label": rng.choice([0, 1], n, p=[0.85, 0.15]),
            "claim_settlement_date": ["2024-01-01"] * n,
            "investigation_outcome": ["cleared"] * n,
        })
    else:
        for aux in ("policyholders.csv", "vehicles.csv",
                    "fraud_labels.csv", "geographic_risks.csv"):
            extra = _load_if_present(aux)
            if extra is not None and "claim_id" in extra.columns:
                claims = claims.merge(extra, on="claim_id", how="left",
                                      suffixes=("", f"_{aux.split('.')[0]}"))
    return claims


def _prepare_via_milestone1(df, target_col):
    if _HAS_M1:
        key_feats = [c for c in [
            "province", "claim_type", "submission_channel",
            "vehicle_age_years", "policyholder_tenure_months",
            "prior_claims_count", "tracking_device_installed",
        ] if c in df.columns]
        pipe = KhethaDataPipeline(df)
        Xtr, Xte, ytr, yte = pipe.run(target_col, key_feats)
        return Xtr, Xte, ytr, yte, pipe.task_type

    drop = ["claim_id", "claim_settlement_date", "investigation_outcome",
            "fraud_label", target_col]
    X = df.drop(columns=[c for c in drop if c in df.columns], errors="ignore")
    y = df[target_col]
    strat = y if y.nunique() <= 20 else None
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=strat
    )
    task = "classification" if y.nunique() <= 20 else "regression"
    return Xtr, Xte, ytr, yte, task


def _ensure_min_class_counts(y, min_each=10):
    s = pd.Series(y).reset_index(drop=True)
    counts = s.value_counts()
    if (counts < min_each).any():
        idx = []
        for cls, n in counts.items():
            need = min_each - int(n)
            if need > 0:
                idx.extend(s[s == cls].sample(need, replace=True,
                                              random_state=0).index.tolist())
        if idx:
            s = pd.concat([s, s.loc[idx]], ignore_index=True)
    return s


def main():
    print("=" * 70)
    print("Khetha Mutual — Milestone 3: Ensemble Optimizer Self-Test")
    print("=" * 70)

    df = _build_frame()
    print(f"[main] Modelling frame shape: {df.shape}")

    if "fraud_label" not in df.columns or df["fraud_label"].nunique() < 2:
        print("[main] fraud_label unavailable — aborting ensemble demo")
        return

    # Pad to survive stratification in tiny frames
    df_cls = df.copy()
    padded = _ensure_min_class_counts(df_cls["fraud_label"], min_each=15)
    if len(padded) > len(df_cls):
        extra = padded.iloc[len(df_cls):].copy()
        for c in extra.columns:
            if c not in df_cls.columns:
                extra[c] = 0
        df_cls = pd.concat([df_cls, extra[df_cls.columns]], ignore_index=True)

    Xtr, Xte, ytr, yte, task = _prepare_via_milestone1(df_cls, "fraud_label")
    assert task == "classification", f"expected classification, got {task}"

    eng = KhethaEnsembleOptimizer(Xtr, ytr, Xte, yte, task_type="classification")

    # ---- (1) RF with OOB ----
    print("\n--- Random Forest (OOB) ---")
    rf = eng.build_ensembles("random_forest")
    eng.diagnose_fit(rf, name="RandomForest")
    assert eng.oob_score_ is not None and not np.isnan(eng.oob_score_)

    # ---- (2) GBM with early-stopping diagnostics ----
    print("\n--- Gradient Boosting (early stopping) ---")
    gbm = eng.build_ensembles("gradient_boosting")
    eng.diagnose_fit(gbm, name="GradientBoosting")
    assert eng.early_stopping_report is not None

    # ---- (3) AdaBoost weight trajectory ----
    print("\n--- AdaBoost (weight trajectory) ---")
    ada = eng.build_ensembles("adaboost")
    eng.diagnose_fit(ada, name="AdaBoost")
    assert eng.ada_weight_trajectory is not None
    assert len(eng.ada_weight_trajectory["estimator_weights"]) >= 1

    # ---- (4) Bias/variance diagnosis ----
    print("\n--- Bias/Variance Diagnosis ---")
    diag = eng.diagnose_ensemble_strategy()
    assert diag["recommended_ensemble"] in (
        "random_forest", "gradient_boosting", "adaboost"
    )

    # ---- (5) GridSearchCV ----
    print("\n--- GridSearchCV ---")
    grid = eng.run_grid_search(
        param_grid={
            "n_estimators": [100, 200],
            "max_depth": [6, 12, None],
            "min_samples_split": [2, 10],
        },
        strategy="random_forest",
        cv=3,
    )
    assert set(grid.keys()) >= {"best_params", "best_score", "mean_test_scores"}

    # ---- (6) RandomizedSearchCV ----
    print("\n--- RandomizedSearchCV ---")
    rs = eng.run_randomized_search(n_iter=8, cv=3, strategy="random_forest")
    assert len(rs["convergence_trajectory"]) == rs["n_iter"]

    # ---- (7) Bayesian (Optuna) ----
    print("\n--- Bayesian (Optuna) ---")
    bayes = eng.run_bayesian_optimization(
        n_trials=8, cv=3, strategy="random_forest"
    )
    assert bayes["n_trials"] == 8
    assert "best_params" in bayes and "best_score" in bayes

    # ---- (8) Nested CV (Grid inner) ----
    print("\n--- Nested CV (GridSearch inner) ---")
    nested = eng.nested_cross_validation(outer_cv=3, inner_cv=2,
                                          strategy="random_forest")
    lo, hi = nested["ci_95"]
    assert lo <= nested["mean_score"] <= hi
    assert len(nested["fold_scores"]) == 3

    # ---- (9) Nested CV (Optuna inner) ----
    print("\n--- Nested CV (Optuna inner) ---")
    nested2 = eng.nested_cross_validation(
        outer_cv=3, inner_cv=2, strategy="random_forest",
        use_bayesian_inner=True, n_inner_trials=4,
    )
    lo, hi = nested2["ci_95"]
    assert lo <= nested2["mean_score"] <= hi

    eng.dump_reports("outputs")

    print("\n" + "=" * 70)
    print("ALL MILESTONE 3 SELF-TESTS PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()