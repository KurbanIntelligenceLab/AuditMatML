"""Synthetic pools and result writing for the experiments."""

import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

RESULTS = Path("results")


def expit(x):
    return 1 / (1 + np.exp(-x))


def logistic_pool(N, intercept, slope, seed):
    """Score s ~ N(0, 1) with P(Y = 1 | s) = expit(intercept + slope s)."""
    rng = np.random.default_rng(seed)
    s = rng.normal(size=N)
    m = expit(intercept + slope * s)
    return s, m, rng.binomial(1, m)


def run_cells(fn, cells, workers=None):
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, cells))


def write_rows(name, rows):
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}.csv"
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path
