"""Synthetic partner data. None of it is real."""
import numpy as np
import pandas as pd

ACTIONS = ["product_training", "renewal_reminder", "security_cross_sell",
           "co_marketing_campaign", "deal_registration_help"]
FEATURES = ["tier", "monthly_sales", "days_since_order", "trainings_done", "open_renewals"]


def make_data(n=5000, seed=42):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({
        "tier": rng.integers(1, 4, n),
        "monthly_sales": rng.gamma(2.0, 50.0, n).round(1),
        "days_since_order": rng.integers(0, 180, n),
        "trainings_done": rng.integers(0, 6, n),
        "open_renewals": rng.integers(0, 10, n),
    })
    # Hidden rules that decide whether a partner accepts each action
    scores = {
        "product_training": 1.0 - 0.8 * X.trainings_done,
        "renewal_reminder": -2.0 + 0.5 * X.open_renewals,
        "security_cross_sell": -3.0 + 0.015 * X.monthly_sales + 0.4 * X.trainings_done,
        "co_marketing_campaign": -3.5 + 1.3 * X.tier,
        "deal_registration_help": -2.0 + 0.025 * X.days_since_order,
    }
    y = pd.DataFrame({a: rng.binomial(1, 1 / (1 + np.exp(-s))) for a, s in scores.items()})
    return X, y
