"""Hyperparameter-optimization objectives on bundled scikit-learn datasets (recreated).

* FunBO's SVM / AdaBoost tasks: the candidate is an acquisition function driving
  GP-based Bayesian optimization of a model's cross-validated error.
* LLaMEA-BO's Bayesmark suite: the candidate is a black-box optimizer class
  ``Optimizer(budget, dim)`` that optimizes the normalized hyperparameter box
  of {RandomForest, SVM, DecisionTree, MLP_SGD, AdaBoost} on {breast, digits,
  wine, iris, diabetes} or 15-feature synthetic regression data; scores are the
  best cross-validated loss found. Synthetic tasks use the published model
  search spaces, not direct optimization of the target-generating function.

The datasets ship with scikit-learn (no download); folds and model sizes are
reduced so that one evaluation takes seconds. Scores are comparable within
this suite only.
"""
from __future__ import annotations

import math

import numpy as np

from .runtime import CandidateError, require

SPACES = {
    "svm": [("C", -3, 3, "log"), ("gamma", -4, 1, "log")],
    "adaboost": [("n_estimators", 1, 100, "int"), ("learning_rate", -3, 0.5, "log")],
    "randomforest": [("n_estimators", 5, 100, "int"), ("max_depth", 1, 15, "int"), ("min_samples_split", 0.01, 0.5, "lin")],
    "decisiontree": [("max_depth", 1, 15, "int"), ("min_samples_split", 0.01, 0.5, "lin"), ("min_samples_leaf", 0.01, 0.49, "lin")],
    "mlp_sgd": [("hidden", 8, 128, "int"), ("alpha", -6, -1, "log"), ("learning_rate_init", -4, -1, "log")],
}
DATASETS = {"breast": "load_breast_cancer", "digits": "load_digits", "wine": "load_wine", "iris": "load_iris", "diabetes": "load_diabetes"}


def _decode(model, u):
    params = {}
    for (name, lo, hi, kind), v in zip(SPACES[model], u):
        x = lo + (hi - lo) * float(np.clip(v, 0, 1))
        params[name] = 10 ** x if kind == "log" else int(round(x)) if kind == "int" else x
    return params


def _estimator(model, params, regression):
    from sklearn import ensemble, neural_network, svm, tree
    if model == "svm":
        return (svm.SVR if regression else svm.SVC)(C=params["C"], gamma=params["gamma"])
    if model == "adaboost":
        cls = ensemble.AdaBoostRegressor if regression else ensemble.AdaBoostClassifier
        return cls(n_estimators=params["n_estimators"], learning_rate=params["learning_rate"], random_state=0)
    if model == "randomforest":
        cls = ensemble.RandomForestRegressor if regression else ensemble.RandomForestClassifier
        return cls(n_estimators=params["n_estimators"], max_depth=params["max_depth"], min_samples_split=params["min_samples_split"], random_state=0)
    if model == "decisiontree":
        cls = tree.DecisionTreeRegressor if regression else tree.DecisionTreeClassifier
        return cls(max_depth=params["max_depth"], min_samples_split=params["min_samples_split"], min_samples_leaf=params["min_samples_leaf"], random_state=0)
    if model == "mlp_sgd":
        cls = neural_network.MLPRegressor if regression else neural_network.MLPClassifier
        return cls(hidden_layer_sizes=(params["hidden"],), alpha=params["alpha"], learning_rate_init=params["learning_rate_init"], solver="sgd", max_iter=200, random_state=0)
    raise ValueError(model)


def make_objective(dataset, model, folds=3, max_samples=600):
    """Return (objective(u in [0,1]^d) -> CV loss, dim). Loss is 1 - accuracy or normalized MSE."""
    try:
        from sklearn import datasets as skd, model_selection, preprocessing, pipeline
    except ImportError as error:  # pragma: no cover
        raise CandidateError(f"scikit-learn is required: {error}") from None
    import warnings
    # load_diabetes defaults to scaling on the full dataset; request raw features.
    data = getattr(skd, DATASETS[dataset])(**({"scaled": False} if dataset == "diabetes" else {}))
    X, y = data.data[:max_samples], data.target[:max_samples]
    regression = dataset == "diabetes"
    dim = len(SPACES[model])
    cv = (model_selection.KFold if regression else model_selection.StratifiedKFold)(folds, shuffle=True, random_state=0)

    def objective(u):
        u = np.asarray(u, dtype=float).ravel()
        require(u.shape == (dim,), f"expected a point of dimension {dim}")
        # Fit preprocessing separately inside each training fold. Fitting a
        # scaler before cross-validation leaks validation-fold statistics.
        est = pipeline.make_pipeline(preprocessing.StandardScaler(), _estimator(model, _decode(model, u), regression))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scores = model_selection.cross_val_score(est, X, y, cv=cv, scoring="neg_mean_squared_error" if regression else "accuracy")
        loss = -float(np.mean(scores)) / float(np.var(y)) if regression else 1 - float(np.mean(scores))
        return loss if math.isfinite(loss) else 1e6
    return objective, dim


def bo_hpo_score(acquisition, dataset, model, budget=15, n_init=4, n_candidates=500, seed=0):
    """Best CV loss found by GP-BO with the candidate acquisition (FunBO contract). Lower is better."""
    from .blackbox import gp_posterior
    objective, dim = make_objective(dataset, model)
    rng = np.random.default_rng(seed)
    X = rng.random((n_init, dim))
    y = np.array([objective(x) for x in X])
    while len(y) < budget:
        Xs = rng.random((n_candidates, dim))
        mu, sigma = gp_posterior(X, y, Xs)
        scores = np.asarray(acquisition(mu, sigma, float(y.min())), dtype=float).ravel()
        require(scores.shape == (n_candidates,) and np.all(np.isfinite(scores)), "acquisition must return one finite score per candidate")
        x = Xs[int(np.argmax(scores))]
        X = np.vstack([X, x])
        y = np.append(y, objective(x))
    return float(y.min())


# Independently implemented from LLaMEA-BO, Appendix A.2.2--A.2.3, and the
# mathematical definitions in LLAMBO's exp_baselines/tpe_single/utils/benchmarks.py
# at 196fe237f60a3d3a2fa53cbf8f474ec20a01dd57. No upstream code or data are copied.
_TREE_SPACE = [
    ("max_depth", 1, 15, "int"), ("max_features", .01, .99, "logit"),
    ("min_impurity_decrease", 0, .5, "lin"), ("min_samples_leaf", .01, .49, "logit"),
    ("min_samples_split", .01, .99, "logit"), ("min_weight_fraction_leaf", .01, .49, "logit"),
]
SYNTHETIC_SPACES = {
    "randomforest": _TREE_SPACE,
    "decisiontree": _TREE_SPACE,
    "svm": [("C", 1, 1e3, "log"), ("gamma", 1e-4, 1e-3, "log"), ("tol", 1e-5, 1e-1, "log")],
    "adaboost": [("n_estimators", 10, 100, "int"), ("learning_rate", 1e-4, 1e1, "log")],
    "mlp_sgd": [
        ("hidden_layer_sizes", 50, 200, "int"), ("alpha", 1e-5, 1e1, "log"),
        ("batch_size", 10, 250, "int"), ("learning_rate_init", 1e-5, 1e-1, "log"),
        ("power_t", .1, .9, "logit"), ("momentum", .001, .999, "logit"),
    ],
}


def synthetic_regression_data(dataset, n_samples=200, seed=0):
    """Paper-distribution recreation: 15 uniform[0,1] features and analytic y.

    The paper does not specify sample count or dataset seed. The local profile
    uses 200 training rows, matching the count in LLAMBO's released training
    arrays, but generates fresh data; those arrays have different input ranges.
    The scales below are part of the cited function definitions.
    """
    require(dataset in SYNTHETIC_SPACES_DATASETS, "unknown synthetic regression dataset")
    X = np.random.default_rng(seed).uniform(0.0, 1.0, size=(n_samples, 15))
    if dataset == "griewank":
        z = 600.0 * X
        y = 1.0 + np.sum(z * z, axis=1) / 4000.0 - np.prod(np.cos(z / np.sqrt(np.arange(1, 16))), axis=1)
    elif dataset == "rosenbrock":
        z = 5.0 * X
        y = np.sum(100.0 * (z[:, 1:] - z[:, :-1] ** 2) ** 2 + (1.0 - z[:, :-1]) ** 2, axis=1)
    else:
        z = 5.12 * X
        # ceil(d/4)=4, not floor(d/4)=3, for the prescribed d=15.
        y = np.sum(z[:, :4] ** 2, axis=1) + np.sum((100.0 * z[:, 4:]) ** 2, axis=1)
    return X, y


SYNTHETIC_SPACES_DATASETS = frozenset(("griewank", "ktablet", "rosenbrock"))


def _synthetic_params(model, u):
    params = {}
    for (name, lo, hi, kind), value in zip(SYNTHETIC_SPACES[model], u):
        if kind == "log":
            x = np.exp(np.log(lo) + value * (np.log(hi) - np.log(lo)))
        elif kind == "logit":
            lower, upper = np.log(lo / (1 - lo)), np.log(hi / (1 - hi))
            x = 1 / (1 + np.exp(-(lower + value * (upper - lower))))
        else:
            x = lo + value * (hi - lo)
        params[name] = int(round(x)) if kind == "int" else float(x)
    return params


def _synthetic_estimator(model, params):
    from sklearn import ensemble, neural_network, svm, tree
    if model == "svm":
        return svm.SVR(kernel="rbf", **params)
    if model == "adaboost":
        return ensemble.AdaBoostRegressor(random_state=0, **params)
    if model == "randomforest":
        return ensemble.RandomForestRegressor(n_estimators=10, random_state=0, **params)
    if model == "decisiontree":
        return tree.DecisionTreeRegressor(random_state=0, **params)
    return neural_network.MLPRegressor(
        solver="sgd", activation="tanh", early_stopping=True, max_iter=40,
        learning_rate="invscaling", nesterovs_momentum=True, random_state=0, **params,
    )


def make_synthetic_objective(dataset, model, folds=5, n_samples=200, data_seed=0):
    """Train the named regressor; return mean CV MSE / variance of raw targets.

    Target scaling is fitted within each training fold (unlike the pinned
    runner's all-training-data scaling). Predictions are returned to raw units
    before scoring. No held-out/generalization or published regret claim is made.
    """
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.model_selection import KFold, cross_val_score
    from sklearn.preprocessing import StandardScaler
    import warnings
    require(model in SYNTHETIC_SPACES, "unknown synthetic regression model")
    X, y = synthetic_regression_data(dataset, n_samples, data_seed)
    dim = len(SYNTHETIC_SPACES[model])
    cv = KFold(folds, shuffle=False)

    def objective(u):
        u = np.asarray(u, dtype=float).ravel()
        require(u.shape == (dim,) and np.all(np.isfinite(u)), f"expected {dim} finite normalized hyperparameters")
        params = _synthetic_params(model, np.clip(u, 0, 1))
        estimator = TransformedTargetRegressor(regressor=_synthetic_estimator(model, params), transformer=StandardScaler())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                scores = cross_val_score(estimator, X, y, cv=cv, scoring="neg_mean_squared_error", error_score="raise")
            except (ValueError, FloatingPointError):
                # Unstable valid MLP settings receive an explicit poor loss.
                return 1e6
        loss = -float(np.mean(scores)) / float(np.var(y))
        return loss if math.isfinite(loss) else 1e6
    return objective, dim


def bayesmark_score(optimizer_class, dataset, model, budget=15, seed=0):
    """Best loss found by ``Optimizer(budget, dim)(objective)`` on the model's normalized hyperparameter box. Lower is better.

    For synthetic datasets the analytical function generates 15D regression
    targets; each objective call actually trains and cross-validates the model.
    """
    if dataset in SYNTHETIC_SPACES_DATASETS:
        objective, dim = make_synthetic_objective(dataset, model)
    else:
        objective, dim = make_objective(dataset, model)
    history = []

    def budgeted(u):
        require(len(history) < budget, f"evaluation budget of {budget} exhausted")
        value = objective(np.clip(np.asarray(u, dtype=float).ravel(), 0, 1))
        history.append(value)
        return value

    np.random.seed(seed)
    try:
        optimizer_class(budget, dim)(budgeted)
    except CandidateError:
        raise
    except Exception as error:  # noqa: BLE001
        if not history:
            raise CandidateError(f"optimizer raised before evaluating anything: {type(error).__name__}: {error}") from None
    require(history, "the optimizer did not evaluate the objective")
    return float(min(history))
