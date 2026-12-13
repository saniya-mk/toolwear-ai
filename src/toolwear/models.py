"""Course-list ML pipelines, small tuning grids, and sensor-group selectors.

Implements strictly the algorithms permitted by Rule R1 using scikit-learn
`Pipeline` objects (`StandardScaler` + estimator) with fixed `random_state`.
"""

from __future__ import annotations

from typing import Any

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from toolwear.features import get_feature_specs

CLASS_ORDER = ["fresh", "moderate", "worn"]
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASS_ORDER)}
ID_TO_CLASS = {idx: name for idx, name in enumerate(CLASS_ORDER)}

SENSOR_GROUPS: dict[str, tuple[str, ...]] = {
    "force_only": ("Fx", "Fy", "Fz"),
    "vibration_only": ("Vx", "Vy", "Vz"),
    "ae_only": ("AE_rms",),
    "force_plus_vibration": ("Fx", "Fy", "Fz", "Vx", "Vy", "Vz"),
    "all_channels": ("Fx", "Fy", "Fz", "Vx", "Vy", "Vz", "AE_rms"),
}


def select_feature_columns_for_group(
    feature_names: list[str],
    group_name: str,
) -> list[str]:
    """Return engineered feature column names belonging to a sensor group."""
    if group_name not in SENSOR_GROUPS:
        raise ValueError(f"Unknown sensor group {group_name!r}; expected one of {list(SENSOR_GROUPS)}")
    prefixes = tuple(f"{ch}_" for ch in SENSOR_GROUPS[group_name])
    selected = [name for name in feature_names if name.startswith(prefixes)]
    if not selected:
        raise ValueError(f"No features matched sensor group {group_name!r}")
    return selected


def get_plain_english_feature_map(cfg: dict[str, Any]) -> dict[str, str]:
    """Map technical feature IDs to plain-English names with units for reports/UI."""
    return {spec.name: f"{spec.description} ({spec.unit})" for spec in get_feature_specs(cfg)}


def build_regression_specs(
    random_state: int = 42,
    n_jobs: int = -1,
) -> dict[str, tuple[Pipeline, dict[str, list[Any]]]]:
    """Return the 6 course-list regression Pipelines and compact tuning grids."""
    return {
        "LinearRegression": (
            Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]),
            {},
        ),
        "DecisionTreeRegressor": (
            Pipeline([("scaler", StandardScaler()), ("model", DecisionTreeRegressor(random_state=random_state))]),
            {
                "model__max_depth": [4, 8, 12],
                "model__min_samples_leaf": [5, 15],
            },
        ),
        "KNeighborsRegressor": (
            Pipeline([("scaler", StandardScaler()), ("model", KNeighborsRegressor())]),
            {
                "model__n_neighbors": [5, 15, 31],
                "model__weights": ["uniform", "distance"],
            },
        ),
        "SVR": (
            Pipeline([("scaler", StandardScaler()), ("model", SVR(kernel="rbf"))]),
            {
                "model__C": [1.0, 10.0, 50.0],
                "model__epsilon": [2.0, 5.0],
                "model__gamma": ["scale"],
            },
        ),
        "RandomForestRegressor": (
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("model", RandomForestRegressor(n_estimators=100, random_state=random_state, n_jobs=n_jobs)),
                ]
            ),
            {
                "model__max_depth": [8, 14, None],
                "model__min_samples_leaf": [3, 10],
            },
        ),
        "MLPRegressor": (
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "model",
                        MLPRegressor(
                            max_iter=400,
                            early_stopping=True,
                            n_iter_no_change=15,
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
            {
                "model__hidden_layer_sizes": [(64, 32), (128, 64)],
                "model__alpha": [0.01, 0.1],
            },
        ),
    }


def build_classification_specs(
    random_state: int = 42,
    n_jobs: int = -1,
) -> dict[str, tuple[Pipeline, dict[str, list[Any]]]]:
    """Return the 6 course-list classification Pipelines and compact tuning grids."""
    return {
        "LogisticRegression": (
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("model", LogisticRegression(max_iter=1000, random_state=random_state)),
                ]
            ),
            {
                "model__C": [0.1, 1.0, 10.0],
            },
        ),
        "DecisionTreeClassifier": (
            Pipeline([("scaler", StandardScaler()), ("model", DecisionTreeClassifier(random_state=random_state))]),
            {
                "model__max_depth": [4, 8, 12],
                "model__min_samples_leaf": [5, 15],
            },
        ),
        "KNeighborsClassifier": (
            Pipeline([("scaler", StandardScaler()), ("model", KNeighborsClassifier())]),
            {
                "model__n_neighbors": [5, 15, 31],
                "model__weights": ["uniform", "distance"],
            },
        ),
        "SVC": (
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("model", SVC(kernel="rbf", probability=True, random_state=random_state)),
                ]
            ),
            {
                "model__C": [1.0, 10.0],
                "model__gamma": ["scale"],
            },
        ),
        "RandomForestClassifier": (
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("model", RandomForestClassifier(n_estimators=100, random_state=random_state, n_jobs=n_jobs)),
                ]
            ),
            {
                "model__max_depth": [8, 14, None],
                "model__min_samples_leaf": [3, 10],
            },
        ),
        "MLPClassifier": (
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "model",
                        MLPClassifier(
                            max_iter=400,
                            early_stopping=True,
                            n_iter_no_change=15,
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
            {
                "model__hidden_layer_sizes": [(64, 32), (128, 64)],
                "model__alpha": [0.01, 0.1],
            },
        ),
    }
