import numpy as np
import pytest

from auditmatml.designs import (
    draw_fixed_size,
    fdp_log_variance,
    isotonic_fit,
    neyman_design,
    population_threshold,
    screen_design,
    uniform_design,
    water_fill,
)
from auditmatml.audit import audit_select


def pool(seed=0, N=4000, base=-2.0, slope=2.0):
    rng = np.random.default_rng(seed)
    s = rng.normal(size=N)
    m = 1 / (1 + np.exp(-(base + slope * s)))
    return s, m, rng.binomial(1, m)


def test_water_fill_hits_budget_and_cap():
    x = np.array([10.0, 1.0, 1.0, 1.0])
    pi = water_fill(x, 2.0)
    assert pi.sum() == pytest.approx(2.0)
    assert pi[0] == 1.0
    assert np.allclose(pi[1:], 1 / 3)


def test_uniform_and_screen_budgets():
    s, _, _ = pool()
    assert uniform_design(len(s), 300).sum() == pytest.approx(300)
    pi = screen_design(s, 500, 100)
    assert pi.sum() == pytest.approx(100)
    assert (pi > 0).sum() == 500
    assert s[pi > 0].min() >= s[pi == 0].max()


def test_population_threshold_controls_null_share_among_top_units():
    s, m, _ = pool()
    pi = uniform_design(len(s), 300)
    k, pstar = population_threshold(s, m, pi, 0.1)
    top = np.argsort(-s)[:k]
    assert (1 - m[top]).mean() <= 0.1 + 1e-9
    assert (1 - m[np.argsort(-s)[: k + 2]]).mean() >= 0.1 - 1e-3
    assert pstar == pytest.approx(0.1 * k / len(s), rel=0.02)


def test_neyman_design_puts_more_mass_above_threshold_than_well_below():
    s, m, _ = pool()
    pi = neyman_design(s, m, 400, 0.1)
    assert pi.sum() == pytest.approx(400)
    k, pstar = population_threshold(s, m, pi, 0.1)
    order = np.argsort(-s)
    above = pi[order[k - 5 : k]].mean()
    below = pi[order[2 * k : 2 * k + 5]].mean()
    assert above > 3 * below
    assert pi.max() <= 0.3 + 1e-9
    assert np.all(pi > 0)


def test_fixed_size_draw_is_exact():
    rng = np.random.default_rng(0)
    pi = np.linspace(0.05, 0.6, 500)
    d = draw_fixed_size(pi, 160, rng)
    assert d.sum() == 160


def test_isotonic_fit_is_monotone_and_averages():
    s = np.array([1.0, 2.0, 3.0, 4.0])
    y = np.array([1, 0, 1, 1])
    fit = isotonic_fit(s, y, shrink=0)
    assert np.allclose(fit(s), [0.5, 0.5, 1, 1])
    assert np.all(np.diff(fit(np.linspace(0, 5, 20))) >= 0)


def test_variance_formula_matches_monte_carlo():
    s, m, y = pool(1, N=6000)
    rng = np.random.default_rng(2)
    order = np.argsort(-s)
    k = 400
    region = np.zeros(len(s), bool)
    region[order[:k]] = True
    H = region & (y == 0)
    pi = np.where(region, 0.25, 0.04)
    w = (1 - pi) / pi
    draws = []
    for _ in range(4000):
        d = rng.uniform(size=len(s)) < pi
        fdp = (d * w * H).sum() / (d * w).sum() * (~d).sum() / (~d & region).sum()
        draws.append(np.log(fdp))
    assert np.var(draws) == pytest.approx(fdp_log_variance(pi, H, region), rel=0.12)


def test_audit_select_excludes_units_with_zero_probability():
    s, m, y = pool()
    pi = screen_design(s, 800, 200)
    out = audit_select(s, y, pi, 0.2, np.random.default_rng(0))
    assert np.all(pi[out.audited] > 0)
    assert np.all(pi[out.shortlist] > 0)
    assert not set(out.audited) & set(out.shortlist)
    assert out.n_true_shortlist == y[out.shortlist].sum()


def test_banded_design_masses_and_order():
    from auditmatml.designs import banded_design

    s = np.arange(100.0)
    pi = banded_design(s, [10, 40], [5.0, 6.0])
    assert pi[s >= 90].sum() == pytest.approx(5.0)
    assert pi[(s >= 60) & (s < 90)].sum() == pytest.approx(6.0)
    assert np.all(pi[s < 60] == 0)


def test_banded_design_rejects_impossible_mass():
    from auditmatml.designs import banded_design

    with pytest.raises(ValueError):
        banded_design(np.arange(100.0), [10], [11.0])


def test_tilted_screen_budget_and_direction():
    from auditmatml.designs import tilted_screen

    s, m, _ = pool()
    pi = tilted_screen(s, m, 1000, 200, 1.0)
    assert pi.sum() == pytest.approx(200)
    assert (pi > 0).sum() == 1000
    order = np.argsort(-s)
    assert pi[order[990]] > pi[order[0]]
    assert np.array_equal(tilted_screen(s, m, 1000, 200, 0.0) > 0, pi > 0)


def test_choose_design_never_reads_pool_labels():
    from auditmatml.audit import choose_design
    from auditmatml.designs import tilted_screen

    s, m, y = pool()
    cands = {"a": tilted_screen(s, m, 600, 100, 0.0), "b": tilted_screen(s, m, 1200, 100, 1.0)}
    rng = np.random.default_rng(0)
    name, size = choose_design(s, m, 100, 0.1, rng, cands, reps=2)
    assert name in cands and size >= 0


def test_pilot_then_chosen_runs_and_separates_pilot_from_shortlist():
    from auditmatml.audit import pilot_then_chosen

    s, m, y = pool(N=3000)
    out, choice, k = pilot_then_chosen(s, y, 60, 100, 0.1, np.random.default_rng(1), reps=1)
    assert not set(out.audited) & set(out.shortlist)
    assert len(out.audited) >= 60


def test_platt_fit_recovers_logistic_slope():
    from auditmatml.designs import platt_fit

    s, m, y = pool(N=20000, base=-2.0, slope=2.0)
    fit = platt_fit(s, y)
    grid = np.array([-1.0, 0.0, 1.0, 2.0])
    assert np.allclose(fit(grid), 1 / (1 + np.exp(-(-2 + 2 * grid))), atol=0.05)


def test_logistic_fit_uses_a_second_feature():
    from auditmatml.designs import logistic_fit

    rng = np.random.default_rng(0)
    s, flag = rng.normal(size=20000), rng.binomial(1, 0.5, 20000)
    p = 1 / (1 + np.exp(-(-2 + 2 * s + 1.5 * flag)))
    y = rng.binomial(1, p)
    fit = logistic_fit(np.column_stack([s, flag]), y)
    assert np.allclose(fit(np.array([[0.0, 1.0], [0.0, 0.0]])), [1 / (1 + np.exp(0.5)), 1 / (1 + np.exp(2))], atol=0.03)


def test_log_rank_fit_is_monotone_and_calibrated_on_a_logistic_pool():
    from auditmatml.designs import log_rank_fit

    s, m, y = pool(N=20000, base=-2.0, slope=2.0)
    fit = log_rank_fit(s, s[:4000], y[:4000])
    grid = np.linspace(-2, 3, 30)
    p = fit(grid)
    assert np.all(np.diff(p) >= -1e-9)
    assert abs(fit(s).mean() - y.mean()) < 0.03


def test_carried_model_follows_the_rank_scale_across_pools():
    from auditmatml.designs import carried_model

    rng = np.random.default_rng(0)
    s_old = rng.normal(size=2000)
    rank_q = np.argsort(np.argsort(-s_old)) / 2000
    y_old = (rng.uniform(size=2000) < np.clip(1 - 3 * rank_q, 0.02, 0.98)).astype(int)
    lab = rng.choice(2000, size=150, replace=False)
    s_new = rng.normal(loc=5.0, scale=3.0, size=800)  # another scale and size
    m = carried_model(s_old, s_old[lab], y_old[lab], s_new)
    order = np.argsort(-s_new)
    assert m.shape == (800,) and np.all((m > 0) & (m < 1))
    assert np.all(np.diff(m[order]) <= 1e-12)  # stable probability falls down the ranking
    assert m[order[0]] > 0.7 and m[order[-1]] < 0.2


def test_water_fill_edge_cases_and_tilted_screen_all_ones():
    from auditmatml.designs import tilted_screen

    with pytest.raises(ValueError):
        water_fill(np.ones(10), 6.0, cap=0.5)
    z = water_fill(np.zeros(10), 4.0, cap=0.6)
    assert z.sum() == pytest.approx(4.0) and np.all((z >= 0) & (z <= 0.6))
    partial = water_fill(np.array([1.0, 1.0, 0.0, 0.0, 0.0]), 2.5, cap=0.8)
    assert partial.sum() == pytest.approx(2.5) and np.allclose(partial[:2], 0.8)
    s = np.arange(100.0)
    pi_tight = tilted_screen(s, np.ones(100), K=30, n=20, gamma=1.0, cap=0.5)
    assert pi_tight.sum() == pytest.approx(20.0) and (pi_tight > 0).sum() == 30


def test_stratified_pilot_and_monotone_logit_rank_fit():
    from auditmatml.designs import monotone_logit_rank_fit, stratified_pilot

    rng = np.random.default_rng(42)
    s = np.linspace(1e4, -1e4, 1000)  # sorted descending, extreme scale
    pilot = stratified_pilot(s, 18, rng)
    assert len(pilot) == 18 and len(np.unique(pilot)) == 18
    assert pilot.min() < 20 and pilot.max() > 700
    # Even if a tiny noisy pilot happens to invert, the monotone prior enforces non-increasing p down the ranking
    y_inv = (np.arange(18) >= 9).astype(int)
    fit = monotone_logit_rank_fit(s, s[pilot], y_inv)
    p = fit(s)
    assert np.all(np.isfinite(p)) and np.all((p > 0) & (p < 1))
    assert np.all(np.diff(p) <= 1e-12)
    g_fn = fit.posterior_null_fn(s, 16, rng)
    g_draws = g_fn(np.arange(len(s)))
    assert g_draws.shape == (16, 1000) and np.all((g_draws >= 0) & (g_draws <= 1))
    assert np.all(np.diff(g_draws, axis=1) >= -1e-12)


def test_choose_pilot_size_and_system_multiplicity_weighting():
    from auditmatml.benchmark import Protocol, simulate_campaign
    from auditmatml.designs import choose_pilot_size, stratified_pilot

    # Small/medium ratio N/B ~ 10 keeps pilot lean (~9 labels), whereas huge N/B ~ 237 keeps full pilot
    assert choose_pilot_size(1101, 110, 0.1) == 9
    assert choose_pilot_size(47339, 200, 0.1) == 25
    # System-multiplicity weighting lowers expected pilot relaxation cost while preserving FDR <= q
    N = 1200
    s, _, y = pool(N=N, seed=31)
    systems = np.array([f"sys_{i // 4}" if i % 2 == 0 else f"solo_{i}" for i in range(N)])
    _, inv, counts = np.unique(systems, return_inverse=True, return_counts=True)
    mult = counts[inv]
    c_blind = np.mean([mult[stratified_pilot(s, 12, np.random.default_rng(k), systems=systems, sys_power=0.0)].mean() for k in range(80)])
    c_sys = np.mean([mult[stratified_pilot(s, 12, np.random.default_rng(k), systems=systems, sys_power=0.5)].mean() for k in range(80)])
    assert c_sys < c_blind
    fdp = []
    pr = Protocol(levels=(0.1,), screen_draws=25)
    for rep in range(120):
        r = simulate_campaign(s, y, 60, rep, systems=systems, protocol=pr, one_class="flat")
        fdp.append(1 - r["true_certified"] / r["certified"] if r["certified"] else 0.0)
    assert np.mean(fdp) <= 0.1 + 3 * np.std(fdp) / np.sqrt(len(fdp))


def test_lcb_score_suppresses_ood_hallucinations_and_keeps_fdr():
    from auditmatml.benchmark import Protocol, simulate_campaign
    from auditmatml.designs import lcb_score
    from auditmatml.theory import certifiable_size

    rng = np.random.default_rng(77)
    N = 2000
    # True underlying stability signal + 5 models; models occasionally hallucinate deep OOD stability on nulls
    latent = np.linspace(2.5, -2.5, N)
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-3.0 * latent)))
    M = latent[:, None] + rng.normal(0.0, 0.15, size=(N, 5))
    # Inject correlated 3-of-5 OOD false-positive spikes on 40 unstable candidates so naive median/mean fail at q=5%
    null_idx = np.nonzero((y == 0) & (latent < 0.0))[0][:40]
    M[null_idx, :3] += 4.5
    # Also inject 1 lagging model outlier on 100 true stables to verify lower-Winsorization protects agreed discoveries
    pos_idx = np.nonzero(y == 1)[0][:100]
    M[pos_idx, 4] -= 4.0

    s_med = np.median(M, axis=1)
    s_lcb = lcb_score(M, lam=1.0, winsor_min=True)
    assert certifiable_size(y[np.argsort(-s_lcb)], 0.05) > 3 * max(certifiable_size(y[np.argsort(-s_med)], 0.05), 1)

    # Verify NaN imputation and exact finite-sample FDR <= q
    M_nan = M.copy()
    M_nan[0, 2] = np.nan
    assert np.all(np.isfinite(lcb_score(M_nan)))
    pr05 = Protocol(levels=(0.05,), screen_draws=30)
    fdp = []
    for rep in range(120):
        r = simulate_campaign(s_lcb, y, 60, rep, protocol=pr05, one_class="flat")
        fdp.append(1 - r["true_certified"] / r["certified"] if r["certified"] else 0.0)
    assert np.mean(fdp) <= 0.05 + 3 * np.std(fdp) / np.sqrt(len(fdp))


def test_sequential_stratified_pilot_subset_consistency_and_fdr():
    from auditmatml.benchmark import Protocol, simulate_campaign
    from auditmatml.designs import sequential_stratified_pilot, stratified_pilot

    N = 2000
    s = np.linspace(5.0, -5.0, N)
    # Sparse pool (all zeros in tail): sequential pilot recovers exact stratified_pilot
    y_sparse = (np.arange(N) < 40).astype(int)
    p_ref = stratified_pilot(s, 14, np.random.default_rng(123))
    p_seq, yp_seq, stopped = sequential_stratified_pilot(
        s, 14, 0.10, np.random.default_rng(123), lambda i: y_sparse[i], max_probe=4
    )
    assert not stopped and np.array_equal(p_seq, p_ref) and np.array_equal(yp_seq, y_sparse[p_ref])

    # Rich pool (positives in tail): stops early after <= 4 tail queries without touching top ranks
    y_rich = np.ones(N, dtype=int)
    p_rich, _, stopped_rich = sequential_stratified_pilot(
        s, 14, 0.10, np.random.default_rng(123), lambda i: y_rich[i], max_probe=4
    )
    assert stopped_rich and len(p_rich) == 2 and p_rich.min() > N // 3

    # Exact finite-sample FDR <= q under sequential tail stopping on a moderately rich pool
    rng = np.random.default_rng(88)
    y_mid = rng.binomial(1, np.where(np.arange(N) < 300, 0.94, 0.65))
    pr = Protocol(levels=(0.10,), screen_draws=30)
    fdp = []
    for rep in range(200):
        r = simulate_campaign(s, y_mid, 60, rep, protocol=pr, one_class="flat")
        fdp.append(1 - r["true_certified"] / r["certified"] if r["certified"] else 0.0)
    assert np.mean(fdp) <= 0.10 + 3 * np.std(fdp) / np.sqrt(len(fdp))

