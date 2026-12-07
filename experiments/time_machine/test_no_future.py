"""Leak tests for the time-machine backtest. Uses the real data in data_pipeline/data/."""
import numpy as np
import pandas as pd
import pytest

from experiments.time_machine.backtest import NUMERIC, WINDOW, load, rows_at


@pytest.fixture(scope="module")
def data():
    return load()


def test_features_ignore_everything_from_the_cutoff_on(data):
    """Change every citation on or after the cutoff: no feature may move."""
    d, hits = data
    t = 1990
    a = rows_at(t, d, hits).set_index("opinion_key")[NUMERIC]
    fake = hits.copy()
    late = fake["citing_year"] >= t
    fake.loc[late, "dissent_key"] = np.random.default_rng(0).permutation(fake.loc[late, "dissent_key"].to_numpy())
    fake = pd.concat([fake, fake[late].assign(citing_case="fake")])      # and add extra future citations
    b = rows_at(t, d, fake).set_index("opinion_key")[NUMERIC]
    pd.testing.assert_frame_equal(a, b)


def test_only_dissents_written_before_the_cutoff(data):
    d, hits = data
    r = rows_at(1995, d, hits)
    assert (r["year"] < 1995).all() and r["latest_date_used"].max() < 1995


def test_answer_is_only_the_window(data):
    d, hits = data
    t = 1985
    r = rows_at(t, d, hits).set_index("opinion_key")
    inside = hits[(hits["citing_year"] >= t) & (hits["citing_year"] < t + WINDOW)]
    assert set(r.index[r["y"] == 1]) == set(inside["dissent_key"]) & set(r.index)
