"""Tests for loading and cleaning. Fast: no model involved."""

import pandas as pd
import pytest

from churn import config
from churn.data import clean, describe, load_raw, split_train_val_test, split_xy


@pytest.fixture(scope="module")
def raw():
    return load_raw()


def test_raw_file_has_the_expected_shape(raw):
    assert len(raw) == 7043
    assert config.TARGET in raw.columns
    assert config.ID_COLUMN in raw.columns


def test_cleaning_leaves_no_missing_values(raw):
    df, report = clean(raw)
    assert df.isna().sum().sum() == 0
    assert report["total_charges_blank"] == 11
    assert report["total_charges_filled"] == 11


def test_cleaning_drops_the_id_and_the_target_stays_binary(raw):
    df, _ = clean(raw)
    assert config.ID_COLUMN not in df.columns
    assert set(df[config.TARGET].unique()) == {0, 1}


def test_total_charges_becomes_numeric(raw):
    df, _ = clean(raw)
    assert pd.api.types.is_float_dtype(df["TotalCharges"])
    # Nobody should be billed a negative amount.
    assert (df["TotalCharges"] >= 0).all()


def test_split_is_stratified_and_disjoint():
    df, _ = clean(load_raw())
    X, y = split_xy(df)
    X_train, X_val, X_test, y_train, y_val, y_test = split_train_val_test(X, y)
    total = len(X_train) + len(X_val) + len(X_test)
    assert total == len(X)
    assert len(X_train) > len(X_test) > len(X_val)
    # The churn rate should be close in all three parts.
    for part in (y_train, y_val, y_test):
        assert abs(part.mean() - y.mean()) < 0.02


def test_describe_reports_a_plausible_churn_rate(raw):
    df, _ = clean(raw)
    facts = describe(df)
    assert 0.2 < facts["churn_rate"] < 0.3
    assert facts["rows"] == len(df)
