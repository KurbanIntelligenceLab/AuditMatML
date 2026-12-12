"""Theorem 1 on fixed pools: only the audit draw is random across replicates."""

import numpy as np

from auditmatml.audit import audit_select
from auditmatml.designs import draw_fixed_size, draw_poisson, neyman_design, screen_design, uniform_design
from auditmatml.simulate import expit, logistic_pool, run_cells, write_rows

N, Q, REPS = 10000, 0.1, 2000


def pools():
    s, m, y = logistic_pool(N, -3.0, 2.0, 11)
    # adversarial pool: the 300 highest scores are all null
    ya = y.copy()
    ya[np.argsort(-s)[:300]] = 0
    return {"logistic": (s, m, y), "top_nulls": (s, m, ya)}


def designs(s, m, y):
    rng = np.random.default_rng(5)
    out = {f"uniform_{n}": uniform_design(N, n) for n in (200, 500, 1000, 2000, 3000)}
    for k, n in ((1000, 300), (500, 100), (3000, 1000)):
        out[f"screen_{k}_{n}"] = screen_design(s, k, n)
    for n in (200, 1000, 3000):
        out[f"neyman_{n}"] = neyman_design(s, m, n, Q)
    out["tilt_up"] = np.clip(0.2 * expit(2 * s) + 0.01, 0, 1)
    out["tilt_up_fixed_size"] = out["tilt_up"]
    out["tilt_down"] = np.clip(0.2 * expit(-2 * s) + 0.01, 0, 1)
    out["tilt_steep"] = np.clip(0.5 * expit(6 * (s - 1)) + 0.002, 0, 1)
    out["random_vector"] = rng.uniform(0.01, 0.4, N)
    out["two_levels"] = rng.choice([0.01, 0.6], N)
    # the design reads the labels. Theorem 1 is conditional on the pool, so this
    # is valid, though no experiment could run it.
    out["labels_favour_nulls"] = np.where(y == 0, 0.2, 0.02)
    out["labels_favour_hits"] = np.where(y == 1, 0.2, 0.02)
    out["labels_noisy_tilt"] = np.clip(np.where(y == 0, 0.3, 0.05) * expit(s + 1), 0.005, 1)
    return out


def one(cell):
    pool_name, design_name = cell
    s, m, y = pools()[pool_name]
    pi = designs(s, m, y)[design_name]
    rng = np.random.default_rng(list(cell[0].encode() + cell[1].encode()))
    fdp, size, true = np.zeros(REPS), np.zeros(REPS), np.zeros(REPS)
    draw = draw_poisson
    if design_name.endswith("fixed_size"):
        audit_size = round(pi.sum())
        draw = lambda p, g: draw_fixed_size(p, audit_size, g)
    for r in range(REPS):
        out = audit_select(s, y, pi, Q, rng, draw=draw)
        fdp[r], size[r], true[r] = out.fdp, len(out.shortlist), out.n_true_shortlist
    return {
        "pool": pool_name,
        "design": design_name,
        "mean_audit": round(float(pi.sum()), 1),
        "fdr": round(float(fdp.mean()), 4),
        "se": round(float(fdp.std(ddof=1) / np.sqrt(REPS)), 4),
        "mean_shortlist": round(float(size.mean()), 1),
        "mean_true": round(float(true.mean()), 1),
        "share_empty": round(float((size == 0).mean()), 3),
    }


if __name__ == "__main__":
    import argparse
    argparse.ArgumentParser(description="Check audit validity on two fixed synthetic pools.").parse_args()
    names = list(designs(*pools()["logistic"]))
    cells = [(p, d) for p in pools() for d in names]
    rows = run_cells(one, cells)
    print(write_rows("sim_validity", rows))
