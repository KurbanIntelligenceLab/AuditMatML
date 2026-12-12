"""Tests for the scaling work: the benchmark metric, the CLI and the nested audit."""

import numpy as np
import pandas as pd

from auditmatml.benchmark import Protocol, conformal_bh, leaderboard, pilot_score, simulate_campaign
from auditmatml.cli import main
from auditmatml.multifidelity import cheap_labels, simulate_adaptive, simulate_nested
from auditmatml.simulate import logistic_pool


def pool(N=4000, seed=0):
    s, m, y = logistic_pool(N, -2.0, 2.0, seed)
    return s, y


def test_conformal_bh_randomised_contains_deterministic():
    rng = np.random.default_rng(0)
    s, y = pool()
    cal = rng.choice(len(s), 200, replace=False)
    test = np.setdiff1d(np.arange(len(s)), cal)
    det, p_det = conformal_bh(s[cal], y[cal], s[test], 0.1)
    ran, p_ran = conformal_bh(s[cal], y[cal], s[test], 0.1, rng.uniform(size=len(test)))
    assert np.all(p_ran <= p_det + 1e-12)
    assert set(det) <= set(ran)


def test_simulate_campaign_fdr_at_most_q():
    s, y = pool(3000, 1)
    P = Protocol(levels=(0.1,), screen_draws=30)
    fdp = []
    for rep in range(150):
        r = simulate_campaign(s, y, 60, rep, protocol=P)
        if r and r["certified"]:
            fdp.append(1 - r["true_certified"] / r["certified"])
        elif r:
            fdp.append(0.0)
    fdp = np.array(fdp)
    assert fdp.mean() <= 0.1 + 3 * fdp.std() / np.sqrt(len(fdp))


def test_leaderboard_orders_better_score_first():
    s, y = pool(3000, 2)
    noisy = s + np.random.default_rng(3).normal(scale=3.0, size=len(s))
    out = leaderboard({"good": s, "noisy": noisy}, y, n_labels=60, draws=10, protocol=Protocol(levels=(0.1,), screen_draws=20))
    assert list(out.model) == ["good", "noisy"]
    assert {"certified_per_label", "fdr", "empty", "true_per_relaxation"} <= set(out.columns)


def test_cli_simulate(tmp_path, capsys):
    s, y = pool(2000, 4)
    f = tmp_path / "pool.csv"
    pd.DataFrame({"score": s, "stable": y}).to_csv(f, index=False)
    out = tmp_path / "out.csv"
    assert main(["simulate", str(f), "--score", "score", "--label", "stable", "--labels", "50", "--draws", "5",
                 "--out", str(out)]) == 0
    assert pd.read_csv(out).certified.notna().all()


def test_nested_audit_valid_with_biased_cheap_labels():
    # the cheap code is biased and noisy; validity at the expensive label must not care
    rng = np.random.default_rng(5)
    N = 3000
    e2 = rng.normal(0.08, 0.08, size=N)
    y2 = (e2 <= 0).astype(int)
    s0 = -e2 + rng.normal(scale=0.15, size=N)
    f1 = cheap_labels(e2, 0.04, world_seed=1, bias=-0.03)
    fdp = []
    for rep in range(150):
        r = simulate_nested(s0, y2, f1, 400, 40, 0.1, rep, sigma1=0.04, protocol=Protocol(levels=(0.1,), screen_draws=20))
        if r:
            fdp.append(1 - r["true_certified"] / r["certified"] if r["certified"] else 0.0)
    fdp = np.array(fdp)
    assert fdp.mean() <= 0.1 + 3 * fdp.std() / np.sqrt(len(fdp))


def test_pilot_score_pick_finds_informative_feature():
    s, y = pool(3000, 6)
    rng = np.random.default_rng(7)
    F = np.column_stack([rng.normal(size=len(s)), s, rng.normal(size=len(s))])
    pilot = rng.choice(len(s), 300, replace=False)
    _, j = pilot_score(F, pilot, y[pilot], "pick")
    assert j == 1
    z, _ = pilot_score(F, pilot, y[pilot], "logit")
    assert np.corrcoef(z, s)[0, 1] > 0.8


def test_simulate_campaign_with_pilot_chosen_score_fdr():
    s, y = pool(3000, 8)
    rng = np.random.default_rng(9)
    F = np.column_stack([s + rng.normal(scale=1.0, size=len(s)), rng.normal(size=len(s))])
    P = Protocol(levels=(0.1,), screen_draws=20)
    fdp = []
    for rep in range(150):
        r = simulate_campaign(s, y, 60, rep, features=F, score_rule="logit", protocol=P)
        if r:
            fdp.append(1 - r["true_certified"] / r["certified"] if r["certified"] else 0.0)
    fdp = np.array(fdp)
    assert fdp.mean() <= 0.1 + 3 * fdp.std() / np.sqrt(len(fdp))


def test_adaptive_branches_on_probe():
    rng = np.random.default_rng(10)
    N = 4000
    e2 = rng.normal(0.08, 0.08, size=N)
    y2 = (e2 <= 0).astype(int)
    f1 = cheap_labels(e2, 0.02, world_seed=2)
    P = Protocol(levels=(0.1,), screen_draws=20)
    good = simulate_adaptive(-e2, y2, f1, 60, 10, 0.1, 0, 0.02, protocol=P)
    bad = simulate_adaptive(rng.normal(size=N), y2, f1, 60, 10, 0.1, 0, 0.02, protocol=P)
    assert good["share"] == 0.1 and bad["share"] == 0.75


def test_recalibrate_moves_prior_toward_pilot():
    from auditmatml.benchmark import recalibrate

    rng = np.random.default_rng(11)
    z = rng.normal(size=2000)
    y = (rng.uniform(size=2000) < 1 / (1 + np.exp(-(z - 2.0)))).astype(int)  # truth: prior is 2 logits too high
    pilot = rng.choice(2000, 400, replace=False)
    p = recalibrate(z, pilot, y[pilot])
    assert abs(p.mean() - y.mean()) < abs(1 / (1 + np.exp(-z)) - y).mean()
    assert abs(p.mean() - y.mean()) < 0.05


def test_one_class_pilot_flat_model_keeps_fdr():
    rng = np.random.default_rng(3)
    N = 1500
    s = rng.normal(size=N)
    y = (rng.uniform(size=N) < 1 / (1 + np.exp(-(2.5 + 2 * s)))).astype(int)  # about 90% positive
    skipped = [simulate_campaign(s, y, 25, seed) for seed in range(40)]
    flat = [simulate_campaign(s, y, 25, seed, one_class="flat") for seed in range(40)]
    assert sum(r is None for r in skipped) > 0
    assert all(r is not None for r in flat)
    fdp = [1 - r["true_certified"] / r["certified"] if r["certified"] else 0.0 for r in flat]
    assert np.mean(fdp) <= 0.2 + 0.05


def test_adopted_protocol_all_stable_pilot_at_strict_q005():
    rng = np.random.default_rng(19)
    N = 1000
    s = np.linspace(2.0, -1.0, N)
    p_true = np.where(np.arange(N) < 850, 0.985, 0.70)  # ~94% positive pool, top 85% ultra-clean
    y = rng.binomial(1, p_true)
    pr05 = Protocol(levels=(0.05,), screen_draws=60)
    certs, fdps = [], []
    for seed in range(60):
        r = simulate_campaign(s, y, 100, seed, protocol=pr05, one_class="flat")
        assert r is not None
        certs.append(r["certified"])
        fdps.append(1 - r["true_certified"] / r["certified"] if r["certified"] else 0.0)
    assert np.mean(certs) > 650  # does not collapse to 0 on all-stable pilots at q=0.05
    assert np.mean(fdps) <= 0.05 + 3 * np.std(fdps) / np.sqrt(len(fdps))


def test_small_pool_and_nested_budget_rollover():
    from auditmatml.benchmark import LEGACY_ADOPTED

    s, y = pool(80, 21)
    assert simulate_campaign(s, y, 100, 0, one_class="flat") is None
    s2, y2 = pool(1200, 22)
    r_leg = simulate_campaign(s2, y2, 60, 0, protocol=LEGACY_ADOPTED, one_class="flat")
    assert r_leg is not None
    # When cheap budget n1 exceeds pool size N, cost_ratio rolls unspent cheap labels into n2
    rng = np.random.default_rng(23)
    e2 = rng.normal(0.02, 0.08, size=600)
    y_exp = (e2 <= 0).astype(int)
    f1 = cheap_labels(e2, 0.03, world_seed=5)
    fdps, n2s = [], []
    for seed in range(80):
        r = simulate_nested(-e2, y_exp, f1, n1=1500, n2=25, q=0.1, seed=seed, sigma1=0.03,
                            protocol=Protocol(levels=(0.1,), screen_draws=30), cost_ratio=30)
        assert r is not None
        n2s.append(r["n2"])
        fdps.append(1 - r["true_certified"] / r["certified"] if r["certified"] else 0.0)
    assert min(n2s) == 25 + (1500 - 600) // 30
    assert np.mean(fdps) <= 0.1 + 3 * np.std(fdps) / np.sqrt(len(fdps))


def test_summarise_draws_kept_target_and_low_compression_gate():
    from auditmatml.benchmark import Protocol, simulate_campaign, summarise_draws

    # When every draw escalates from target_q=0.1 to q=0.2, kept_target must report 0.0, not 1.0
    s = np.linspace(1.0, -1.0, 2000)
    y = np.zeros(2000, dtype=int)
    rows = [simulate_campaign(s, y, 60, rep, design_model=np.zeros(2000), one_class="flat") for rep in range(10)]
    assert all(r["q"] == 0.2 for r in rows)
    summary = summarise_draws(rows)
    assert summary["kept_target"] == 0.0
    assert "fdr_sem" in summary and "fdr_final_sem" in summary

    # Low-compression pool (N <= 6.5 * B) spends zero pilot labels and controls FDR <= q
    rng = np.random.default_rng(31)
    N_low = 500
    s_low = np.linspace(2.0, -2.0, N_low)
    y_low = rng.binomial(1, 1.0 / (1.0 + np.exp(-2.0 * s_low)))
    r_low = simulate_campaign(s_low, y_low, 100, 0, protocol=Protocol(levels=(0.1,)), one_class="flat")
    assert r_low["pilot_used"] == 0 and r_low["K"] == N_low


def test_subsystem_relaxation_count_and_gnome_bridged_score():
    import pytest

    from auditmatml.benchmark import simulate_campaign, subsystem_relaxation_count

    systems = np.array(["Fe-Li-O", "Fe-O", "Li-O", "Fe-O", "Cu-O", "Fe-Li-O-S", "Li"])
    # Auditing index 0 ("Fe-Li-O") must count indices 0, 1, 2, 3, 6 (5 structures), excluding "Cu-O" and superset "Fe-Li-O-S"
    assert subsystem_relaxation_count(systems, [0]) == 5
    assert subsystem_relaxation_count(systems, [4]) == 1
    assert subsystem_relaxation_count(systems, []) == 0

    rng = np.random.default_rng(42)
    sys_pool = rng.choice(["A-B-C", "A-B", "B-C", "A-D", "D-E"], size=600)
    s = np.linspace(2.0, -2.0, 600)
    y = (s > 0.0).astype(int)
    r_own = simulate_campaign(s, y, 40, 0, systems=sys_pool, protocol=Protocol(levels=(0.1,)), one_class="flat",
                              subsystem_closure=False)
    r_sub = simulate_campaign(s, y, 40, 0, systems=sys_pool, protocol=Protocol(levels=(0.1,)), one_class="flat",
                              subsystem_closure=True)
    assert r_sub["relaxed"] >= r_own["relaxed"]

    pytest.importorskip("pymatgen")
    from auditmatml.footing import gnome_bridged_score, mp2020_compatibility_shift

    shifts = mp2020_compatibility_shift(["NaCl", "Li2O", "FeCu"])
    assert shifts.shape == (3,)
    # Halide/oxide anions carry non-zero MP2020 corrections whereas intermetallic FeCu has zero correction
    assert shifts[0] < -0.1 and shifts[2] == 0.0
    sc = gnome_bridged_score(["NaCl", "FeCu", "FeCu"], [-0.35, -0.02, -0.02], [-0.01, -0.02, 0.25])
    # Matching MP+OQMD decomposition energy ranks strictly above large cross-hull discrepancy
    assert sc[1] > sc[2]

