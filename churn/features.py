"""One preprocessing pipeline, shared by all three models.

Keeping the preprocessing inside the scikit-learn Pipeline is what stops
leakage: the scaler and the encoder are fitted on the training fold only,
every time, including inside cross-validation.
"""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric, config.NUMERIC_FEATURES),
        ("bin", "passthrough", config.BINARY_FEATURES),
        ("cat", categorical, config.CATEGORICAL_FEATURES),
    ])


def feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Readable names for the columns the preprocessor outputs."""
    names = list(config.NUMERIC_FEATURES) + list(config.BINARY_FEATURES)
    encoder = preprocessor.named_transformers_["cat"].named_steps["encode"]
    names += list(encoder.get_feature_names_out(config.CATEGORICAL_FEATURES))
    return names
