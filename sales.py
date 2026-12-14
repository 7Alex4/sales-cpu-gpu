"""Deterministic Swiss sales in centimes, with an independent NumPy oracle."""

from hashlib import sha256

import numpy as np
import pandas as pd

ROWS = 1_000_000
SEED = 42
KEYS = ["month", "channel", "category"]
VALUES = ["orders", "revenue", "margin"]


def make_orders() -> pd.DataFrame:
    rng = np.random.Generator(np.random.PCG64(SEED))
    price = rng.integers(500, 50_001, ROWS)
    return pd.DataFrame(
        {
            "month": rng.integers(1, 13, ROWS),
            "channel": rng.integers(0, 3, ROWS),
            "category": rng.integers(0, 10, ROWS),
            "quantity": rng.integers(1, 6, ROWS),
            "price": price,
            "cost": price * rng.integers(40, 106, ROWS) // 100,
            "cancelled": rng.integers(0, 100, ROWS) < 7,
        }
    )


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    paid = frame.loc[~frame["cancelled"]].copy()
    paid["orders"] = 1
    paid["revenue"] = paid["quantity"] * paid["price"]
    paid["margin"] = paid["revenue"] - paid["quantity"] * paid["cost"]
    return paid.groupby(KEYS, sort=False)[VALUES].sum().reset_index()


def canonical(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[KEYS + VALUES].sort_values(KEYS).reset_index(drop=True)


def reference(frame: pd.DataFrame) -> pd.DataFrame:
    """Compute each of the 360 expected groups without DataFrame groupby."""
    keep = np.logical_not(frame.cancelled.to_numpy())
    index = ((frame.month.to_numpy() - 1) * 3 + frame.channel.to_numpy()) * 10
    index = index + frame.category.to_numpy()
    quantity = frame.quantity.to_numpy() * keep
    turnover = frame.price.to_numpy() * quantity
    gross = (frame.price.to_numpy() - frame.cost.to_numpy()) * quantity
    totals = np.zeros((360, 3), dtype=np.int64)
    np.add.at(totals, index, np.column_stack((keep, turnover, gross)))
    groups = np.arange(360)
    result = pd.DataFrame(totals, columns=VALUES)
    result["month"] = groups // 30 + 1
    result["channel"] = (groups // 10) % 3
    result["category"] = groups % 10
    return canonical(result[result.orders > 0])


def fingerprint(frame: pd.DataFrame) -> str:
    return sha256(canonical(frame).to_numpy(dtype="<i8").tobytes()).hexdigest()
