# A/B Test Analysis: one-page checkout experiment

A complete, decision-ready analysis of an e-commerce checkout experiment, done the way product
analytics teams do it: plan the sample size, check the randomisation, test the primary metric,
check revenue and a guardrail, reduce variance with **CUPED**, and write a ship / don't-ship memo.

**Experiment:** an Indian e-commerce app tests a one-page checkout with UPI pre-selected
(treatment) against the current 3-step checkout (control), 50/50 split, 14 days.

## Data
`simulate.py` generates **synthetic** data for 200,000 users with a **known true effect**
(+8% relative conversion lift, 3.00% → 3.24%), so the analysis can be checked against the truth.
Each user has a 30-day pre-experiment spend that is correlated with their spend during the test,
which is what CUPED uses.

Columns: `user_id, group, first_seen, pre_spend_30d, converted, revenue, refunded`.

## What the analysis does
| Step | Method | Why |
|---|---|---|
| 0. Plan | Sample size for two proportions (α = 0.05, power = 0.8) | Decide the test length before starting, not while watching |
| 1. Trust | Sample ratio mismatch (chi-square) | A broken 50/50 split means a bug, and the results cannot be trusted |
| 2. Primary metric | Two-proportion z-test with 95% CI on conversion | The main decision metric |
| 3. Revenue per user | Welch t-test plus bootstrap CI | Revenue is heavy-tailed, so the bootstrap avoids a normality assumption |
| 4. Variance reduction | CUPED with pre-experiment spend | Same effect, narrower CI: fewer users needed for the same certainty |
| 5. Guardrail | Refund rate among buyers | A faster checkout must not cause more wrong orders |
| 6. Peeking | A/A simulation: look once vs check daily | Shows how stopping at the first p < 0.05 inflates false positives |

**Decision rule:** ship only if the split passes the SRM check, conversion improves with a 95% CI
above zero, and the refund-rate guardrail is not significantly worse.

## Run it
```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python simulate.py                # creates experiment.csv
python analyze.py                 # writes report.md, conversion.png, lift_over_time.png
python -m pytest -q               # unit tests
```

`report.md` is the decision memo: every number in it is computed from the data, and it states the
decision and the reasons.

## What to look for
- Whether the measured lift and its CI cover the true +8%.
- How much narrower the revenue CI gets with CUPED.
- `lift_over_time.png`: the lift estimate swings in the first days and settles later. This is
  why the test length is fixed in advance.
- The peeking simulation: checking every day turns a 5% false-positive rate into a much higher one.

## Files
| File | Purpose |
|---|---|
| `simulate.py` | Generates the experiment data with a known effect |
| `stats_tests.py` | SRM, z-test, Welch, bootstrap, CUPED, sample size, peeking simulation |
| `analyze.py` | Runs the analysis and writes the decision memo and charts |
| `test_stats.py` | Unit tests, checked against hand calculations and scipy |
