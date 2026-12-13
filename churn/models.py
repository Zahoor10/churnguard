"""The three candidate models, wrapped in the same preprocessing pipeline."""

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from . import config
from .features import build_preprocessor


def build_models() -> dict[str, Pipeline]:
    """Three models chosen to be different from each other, not to be many.

    * Logistic regression: the baseline. Linear, fast, easy to explain, and
      its coefficients say which direction each feature pushes.
    * Random forest: many deep trees averaged, so it can pick up interactions
      the linear model misses, and it does not care about feature scaling.
    * Gradient boosting: shallow trees added one at a time, each fixing the
      last one's mistakes. Usually the strongest on tabular data this size.

    Churn is about 27% of the data, so the two models that support it get
    class_weight="balanced": a missed churner is worse for the business than
    one extra retention call.
    """
    return {
        "logistic_regression": Pipeline([
            ("prep", build_preprocessor()),
            ("model", LogisticRegression(
                max_iter=2000, class_weight="balanced", random_state=config.RANDOM_STATE
            )),
        ]),
        "random_forest": Pipeline([
            ("prep", build_preprocessor()),
            ("model", RandomForestClassifier(
                n_estimators=300, min_samples_leaf=10, max_features="sqrt",
                class_weight="balanced_subsample", n_jobs=-1,
                random_state=config.RANDOM_STATE,
            )),
        ]),
        "gradient_boosting": Pipeline([
            ("prep", build_preprocessor()),
            ("model", GradientBoostingClassifier(
                n_estimators=200, learning_rate=0.05, max_depth=3,
                subsample=0.9, random_state=config.RANDOM_STATE,
            )),
        ]),
    }
