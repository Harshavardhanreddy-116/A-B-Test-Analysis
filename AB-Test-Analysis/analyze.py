"""Analyse the checkout experiment and write a decision memo.

Usage:
    python simulate.py     # once, creates experiment.csv
    python analyze.py      # writes report.md and two charts
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from stats_tests import (bootstrap_diff_ci, cuped_adjust, peeking_false_positive_rate,  # noqa: E402
                         sample_size_proportions, srm_check, two_proportion_ztest, welch_ttest)

HERE = Path(__file__).resolve().parent


def pct(x: float, digits: int = 2) -> str:
    return f"{100 * x:.{digits}f}%"


def main() -> None:
    path = HERE / "experiment.csv"
    if not path.exists():
        raise SystemExit("experiment.csv not found. Run:  python simulate.py")
    df = pd.read_csv(path)
    c, t = df[df["group"] == "control"], df[df["group"] == "treatment"]

    # 0. Planning: how many users did we need?
    n_needed = sample_size_proportions(p_base=0.03, mde_rel=0.08)

    # 1. Trust check
    srm_p = srm_check(len(c), len(t))

    # 2. Primary metric: conversion
    conv = two_proportion_ztest(c["converted"].sum(), len(c), t["converted"].sum(), len(t))

    # 3. Secondary metric: revenue per user (heavy-tailed -> also bootstrap)
    rpu = welch_ttest(c["revenue"], t["revenue"])
    boot_lo, boot_hi = bootstrap_diff_ci(c["revenue"].to_numpy(), t["revenue"].to_numpy())

    # 4. CUPED on revenue per user
    adj, theta = cuped_adjust(df["revenue"].to_numpy(), df["pre_spend_30d"].to_numpy())
    df["revenue_cuped"] = adj
    c_adj, t_adj = df.loc[df["group"] == "control", "revenue_cuped"], df.loc[df["group"] == "treatment", "revenue_cuped"]
    rpu_cuped = welch_ttest(c_adj, t_adj)
    width_raw = rpu.ci_high - rpu.ci_low
    width_cuped = rpu_cuped.ci_high - rpu_cuped.ci_low
    var_reduction = 1 - np.var(adj, ddof=1) / np.var(df["revenue"], ddof=1)

    # 5. Guardrail: refund rate among buyers must not get worse
    buyers_c, buyers_t = c[c["converted"] == 1], t[t["converted"] == 1]
    refund = two_proportion_ztest(buyers_c["refunded"].sum(), len(buyers_c), buyers_t["refunded"].sum(), len(buyers_t))

    # 6. Why we did not peek
    fpr_end, fpr_peek = peeking_false_positive_rate()

    ship = srm_p >= 0.001 and conv.significant and conv.ci_low > 0 and not (refund.significant and refund.abs_diff > 0)
    decision = "SHIP the one-page checkout" if ship else "DO NOT SHIP yet"

    lines = [
        "# Checkout experiment: decision memo", "",
        f"**Decision: {decision}.**", "",
        "## Setup",
        f"- {len(df):,} users randomised 50/50 over 14 days (synthetic data, true lift = +8% relative).",
        f"- Planned sample size to detect +8% on a 3% conversion rate with 80% power: "
        f"**{n_needed:,} users per group**. We had {min(len(c), len(t)):,}.", "",
        "## 1. Can we trust the split?",
        f"- Control {len(c):,} vs treatment {len(t):,}. SRM chi-square p = {srm_p:.3f} "
        f"({'OK' if srm_p >= 0.001 else 'MISMATCH: stop and investigate'}).", "",
        "## 2. Primary metric: conversion rate",
        f"- Control {pct(conv.control)} vs treatment {pct(conv.treatment)}: "
        f"{conv.rel_lift:+.1%} relative lift.",
        f"- Difference {conv.abs_diff * 100:+.2f} percentage points, 95% CI "
        f"[{conv.ci_low * 100:+.2f}, {conv.ci_high * 100:+.2f}] pp, p = {conv.p_value:.4f}.", "",
        "## 3. Revenue per user",
        f"- Control Rs {rpu.control:,.1f} vs treatment Rs {rpu.treatment:,.1f} ({rpu.rel_lift:+.1%}), "
        f"Welch p = {rpu.p_value:.4f}, 95% CI [Rs {rpu.ci_low:+.2f}, Rs {rpu.ci_high:+.2f}].",
        f"- Bootstrap 95% CI (no normality assumption): [Rs {boot_lo:+.2f}, Rs {boot_hi:+.2f}].", "",
        "## 4. CUPED (using each user's spend in the 30 days before the test)",
        f"- theta = {theta:.3f}; variance of revenue per user reduced by {var_reduction:.1%}.",
        f"- CI width: Rs {width_raw:.2f} raw vs Rs {width_cuped:.2f} with CUPED "
        f"({1 - width_cuped / width_raw:.0%} narrower), p = {rpu_cuped.p_value:.4f}.",
        "- Same expected effect, less noise: the same test could reach a decision with fewer users.", "",
        "## 5. Guardrail: refund rate among buyers",
        f"- Control {pct(refund.control)} vs treatment {pct(refund.treatment)}, p = {refund.p_value:.3f} "
        f"({'no significant increase' if not (refund.significant and refund.abs_diff > 0) else 'WORSE: investigate'}).", "",
        "## 6. Why we waited 14 days instead of checking daily",
        f"- In 2,000 simulated A/A tests (no real difference), looking once at the end gave "
        f"{fpr_end:.1%} false positives; checking every day and stopping at the first p < 0.05 gave "
        f"**{fpr_peek:.1%}**.",
        "- Peeking turns a 5% error rate into a much higher one. Fix the duration up front, or use a "
        "sequential test designed for repeated looks.", "",
        "## Decision rule used",
        "Ship only if: the split passes the SRM check, conversion improves with a 95% CI above zero, "
        "and the refund-rate guardrail is not significantly worse.", "",
    ]
    (HERE / "report.md").write_text("\n".join(lines), encoding="utf-8")
    plot_conversion(conv)
    plot_daily(df)
    print("\n".join(lines))


def plot_conversion(conv) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    vals = [conv.control * 100, conv.treatment * 100]
    ax.bar(["Control", "Treatment"], vals, color=["#a0aec0", "#2b6cb0"])
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.2f}%", ha="center", va="bottom")
    ax.set_ylabel("Conversion rate (%)")
    ax.set_title(f"Conversion: {conv.rel_lift:+.1%} relative lift (p = {conv.p_value:.4f})")
    fig.tight_layout()
    fig.savefig(HERE / "conversion.png", dpi=130)
    plt.close(fig)


def plot_daily(df: pd.DataFrame) -> None:
    """Cumulative relative lift by day: shows why early numbers bounce around."""
    df = df.sort_values("first_seen")
    daily = df.groupby(["first_seen", "group"])["converted"].agg(["sum", "count"]).unstack("group")
    cum = daily.cumsum()
    rate_c = cum[("sum", "control")] / cum[("count", "control")]
    rate_t = cum[("sum", "treatment")] / cum[("count", "treatment")]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(range(1, len(cum) + 1), (rate_t / rate_c - 1) * 100, marker="o", color="#2b6cb0")
    ax.axhline(8, color="green", linestyle="--", label="True lift (+8%)")
    ax.axhline(0, color="grey", linewidth=0.8)
    ax.set_xlabel("Day of experiment")
    ax.set_ylabel("Cumulative relative lift (%)")
    ax.set_title("Lift estimate over time")
    ax.legend()
    fig.tight_layout()
    fig.savefig(HERE / "lift_over_time.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
