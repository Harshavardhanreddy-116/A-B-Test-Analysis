"""Unit tests.  Run:  python -m pytest -q"""
import numpy as np
import pytest
from scipy import stats

from simulate import simulate
from stats_tests import (bootstrap_diff_ci, cuped_adjust, peeking_false_positive_rate, sample_size_proportions,
                         srm_check, two_proportion_ztest, welch_ttest)


def test_srm():
    assert srm_check(50_000, 50_000) == pytest.approx(1.0)
    assert srm_check(50_500, 49_500) < 0.01  # a 50.5/49.5 split on 100k users is a real mismatch


def test_two_proportion_ztest_matches_hand_calculation():
    r = two_proportion_ztest(300, 10_000, 360, 10_000)
    p = 660 / 20_000
    z = (0.036 - 0.030) / np.sqrt(p * (1 - p) * 2 / 10_000)
    assert r.p_value == pytest.approx(2 * stats.norm.sf(z))
    assert r.rel_lift == pytest.approx(0.2)
    assert r.ci_low < r.abs_diff < r.ci_high


def test_welch_matches_scipy():
    rng = np.random.default_rng(0)
    a, b = rng.normal(10, 2, 500), rng.normal(10.5, 3, 400)
    r = welch_ttest(a, b)
    assert r.p_value == pytest.approx(stats.ttest_ind(b, a, equal_var=False).pvalue)
    assert r.ci_low < r.abs_diff < r.ci_high


def test_bootstrap_ci_contains_true_difference():
    rng = np.random.default_rng(1)
    a, b = rng.exponential(100, 3000), rng.exponential(110, 3000)
    lo, hi = bootstrap_diff_ci(a, b, n_boot=500)
    assert lo < b.mean() - a.mean() < hi


def test_cuped_reduces_variance_and_keeps_mean():
    rng = np.random.default_rng(2)
    x = rng.normal(100, 20, 5000)
    y = 0.8 * x + rng.normal(0, 5, 5000)
    adj, theta = cuped_adjust(y, x)
    assert theta == pytest.approx(0.8, abs=0.05)
    assert adj.var() < 0.2 * y.var()
    assert adj.mean() == pytest.approx(y.mean())


def test_sample_size_reasonable():
    n = sample_size_proportions(0.03, 0.08)
    assert 70_000 < n < 90_000  # about 80k users per group for +8% on a 3% base
    assert sample_size_proportions(0.03, 0.16) < n  # bigger effect needs fewer users


def test_peeking_inflates_false_positives():
    end, peek = peeking_false_positive_rate(n_sims=400)
    assert end < 0.1
    assert peek > end


def test_simulation_split_and_columns():
    df = simulate(n_users=10_000)
    assert set(df["group"]) == {"control", "treatment"}
    assert abs((df["group"] == "control").mean() - 0.5) < 0.03
    assert {"pre_spend_30d", "converted", "revenue", "refunded"} <= set(df.columns)
    assert (df.loc[df["converted"] == 0, "revenue"] == 0).all()
