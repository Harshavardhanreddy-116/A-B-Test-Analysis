"""Statistical tools for A/B tests: SRM check, proportion and mean tests, bootstrap,
CUPED variance reduction, sample-size planning and a peeking simulation."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class TestResult:
    control: float
    treatment: float
    abs_diff: float
    rel_lift: float
    ci_low: float
    ci_high: float
    p_value: float

    @property
    def significant(self) -> bool:
        return self.p_value < 0.05


def srm_check(n_control: int, n_treatment: int, expected_share: float = 0.5) -> float:
    """Sample ratio mismatch: chi-square p-value that the split matches the plan.
    p < 0.001 means the randomisation or logging is broken and results must not be trusted."""
    total = n_control + n_treatment
    expected = [total * expected_share, total * (1 - expected_share)]
    return float(stats.chisquare([n_control, n_treatment], f_exp=expected).pvalue)


def two_proportion_ztest(x_c: int, n_c: int, x_t: int, n_t: int, alpha: float = 0.05) -> TestResult:
    """Pooled z-test for conversion rates, with an unpooled (Wald) CI for the difference."""
    p_c, p_t = x_c / n_c, x_t / n_t
    p_pool = (x_c + x_t) / (n_c + n_t)
    se_pool = np.sqrt(p_pool * (1 - p_pool) * (1 / n_c + 1 / n_t))
    z = (p_t - p_c) / se_pool
    p_value = 2 * stats.norm.sf(abs(z))
    se = np.sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)
    zc = stats.norm.ppf(1 - alpha / 2)
    diff = p_t - p_c
    return TestResult(p_c, p_t, diff, diff / p_c, diff - zc * se, diff + zc * se, float(p_value))


def welch_ttest(control: np.ndarray, treatment: np.ndarray, alpha: float = 0.05) -> TestResult:
    """Difference in means with unequal variances (e.g. revenue per user)."""
    control, treatment = np.asarray(control, float), np.asarray(treatment, float)
    m_c, m_t = control.mean(), treatment.mean()
    v_c, v_t = control.var(ddof=1) / len(control), treatment.var(ddof=1) / len(treatment)
    se = np.sqrt(v_c + v_t)
    dof = (v_c + v_t) ** 2 / (v_c ** 2 / (len(control) - 1) + v_t ** 2 / (len(treatment) - 1))
    t_crit = stats.t.ppf(1 - alpha / 2, dof)
    p_value = stats.ttest_ind(treatment, control, equal_var=False).pvalue
    diff = m_t - m_c
    return TestResult(m_c, m_t, diff, diff / m_c, diff - t_crit * se, diff + t_crit * se, float(p_value))


def bootstrap_diff_ci(control, treatment, stat=np.mean, n_boot: int = 2000, alpha: float = 0.05,
                      seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI for stat(treatment) - stat(control); no normality assumption."""
    rng = np.random.default_rng(seed)
    control, treatment = np.asarray(control), np.asarray(treatment)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        diffs[i] = stat(rng.choice(treatment, len(treatment))) - stat(rng.choice(control, len(control)))
    return float(np.quantile(diffs, alpha / 2)), float(np.quantile(diffs, 1 - alpha / 2))


def cuped_adjust(y: np.ndarray, x_pre: np.ndarray) -> tuple[np.ndarray, float]:
    """CUPED: remove the part of the metric explained by the same user's pre-experiment
    behaviour. Same expected treatment effect, lower variance -> narrower CIs.
    theta is estimated on both groups pooled, which keeps the estimate unbiased."""
    y, x_pre = np.asarray(y, float), np.asarray(x_pre, float)
    theta = np.cov(y, x_pre, ddof=1)[0, 1] / np.var(x_pre, ddof=1)
    return y - theta * (x_pre - x_pre.mean()), float(theta)


def sample_size_proportions(p_base: float, mde_rel: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Users needed per group to detect a relative lift of mde_rel on a conversion rate."""
    p1, p2 = p_base, p_base * (1 + mde_rel)
    p_bar = (p1 + p2) / 2
    z_a, z_b = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    n = (z_a * np.sqrt(2 * p_bar * (1 - p_bar)) + z_b * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2 / (p2 - p1) ** 2
    return int(np.ceil(n))


def peeking_false_positive_rate(n_sims: int = 2000, n_per_day: int = 1000, days: int = 14,
                                p: float = 0.03, seed: int = 1) -> tuple[float, float]:
    """A/A simulation (no real difference). Returns the false-positive rate when you
    (a) look once at the end, and (b) check every day and stop at the first p < 0.05."""
    rng = np.random.default_rng(seed)
    end_hits = peek_hits = 0
    for _ in range(n_sims):
        xc = rng.binomial(n_per_day, p, days).cumsum()
        xt = rng.binomial(n_per_day, p, days).cumsum()
        n = n_per_day * np.arange(1, days + 1)
        pooled = (xc + xt) / (2 * n)
        se = np.sqrt(pooled * (1 - pooled) * (2 / n))
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.where(se > 0, (xt - xc) / n / se, 0.0)
        pvals = 2 * stats.norm.sf(np.abs(z))
        end_hits += pvals[-1] < 0.05
        peek_hits += (pvals < 0.05).any()
    return end_hits / n_sims, peek_hits / n_sims
