"""Simulate a two-week checkout experiment for an Indian e-commerce app.

Control:   current 3-step checkout
Treatment: one-page checkout with UPI pre-selected

The data is synthetic, with a known true effect, so the analysis can be checked against
the truth. Each user has a pre-experiment spend (last 30 days) that is correlated with
their spend during the test; CUPED uses it to reduce variance.

Usage:  python simulate.py  -> writes experiment.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SEED = 7
N_USERS = 200_000             # about 100k per group, above the ~80k the power analysis asks for
BASE_CONVERSION = 0.030
TRUE_RELATIVE_LIFT = 0.08      # treatment converts 8% better (3.00% -> 3.24%)
AOV_MEAN_RS = 1_450            # average order value in rupees
REFUND_RATE = 0.04             # guardrail metric, same in both groups


def simulate(n_users: int = N_USERS, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    group = np.where(rng.random(n_users) < 0.5, "control", "treatment")
    start = pd.Timestamp("2025-09-01")
    first_seen = start + pd.to_timedelta(rng.integers(0, 14, n_users), unit="D")

    # users differ in how likely they are to buy; this also drives past spend
    propensity = rng.lognormal(mean=0.0, sigma=0.6, size=n_users)
    propensity /= propensity.mean()
    pre_spend = rng.gamma(shape=1.2, scale=900 * propensity)

    p_convert = BASE_CONVERSION * propensity * np.where(group == "treatment", 1 + TRUE_RELATIVE_LIFT, 1.0)
    converted = rng.random(n_users) < np.clip(p_convert, 0, 1)
    order_value = np.where(converted, rng.lognormal(np.log(AOV_MEAN_RS) - 0.18, 0.6, n_users), 0.0)
    revenue = order_value + 0.15 * pre_spend * converted  # loyal users also buy add-ons
    refunded = converted & (rng.random(n_users) < REFUND_RATE)

    return pd.DataFrame({
        "user_id": np.arange(1, n_users + 1),
        "group": group,
        "first_seen": first_seen.date,
        "pre_spend_30d": pre_spend.round(2),
        "converted": converted.astype(int),
        "revenue": revenue.round(2),
        "refunded": refunded.astype(int),
    })


if __name__ == "__main__":
    df = simulate()
    df.to_csv("experiment.csv", index=False)
    print(df.groupby("group")[["converted", "revenue"]].mean())
    print(f"Wrote experiment.csv with {len(df):,} users")
