import numpy as np
import pytest

from auditmatml.theory import (
    asymptotic_best_K,
    best_screen,
    certifiable_size,
    null_fraction,
    screen_shortlist,
)


def test_null_fraction_is_cumulative():
    assert np.allclose(null_fraction([1, 0, 1, 0]), [0, 0.5, 1 / 3, 0.5])


def test_certifiable_size_stops_where_null_share_passes_q():
    y = np.array([1] * 90 + [0] * 10 + [0] * 100)
    assert certifiable_size(y, 0.1) == 100


def test_granularity_term_blocks_tiny_audits():
    y = np.array([1] * 90 + [0] * 10 + [0] * 100)
    assert screen_shortlist(y, 200, 5, 0.1)[0] == 0.0
    size, R = screen_shortlist(y, 200, 150, 0.1)
    assert R > 0 and size == pytest.approx((1 - 150 / 200) * R)


def test_shortlist_cannot_exceed_unaudited_units():
    y = np.ones(1000, dtype=int)
    size, R = screen_shortlist(y, 500, 100, 0.1)
    assert R == 500 and size == pytest.approx(400)


def test_best_screen_picks_an_interior_K_on_a_sloped_pool():
    rng = np.random.default_rng(0)
    s = np.sort(rng.normal(size=20000))[::-1]
    y = rng.binomial(1, 1 / (1 + np.exp(-(-3 + 2 * s))))
    K, pred, preds = best_screen(y, 300, 0.1, [500, 1000, 2000, 4000, 8000, 16000])
    assert 1000 <= K <= 8000
    assert pred > 0


def test_asymptotic_best_K_scales_with_n():
    k1 = asymptotic_best_K(1000, 1e-4, 100, 0.1)
    k2 = asymptotic_best_K(1000, 1e-4, 400, 0.1)
    assert k2 / k1 == pytest.approx(4, rel=0.1)


def test_high_probability_shortlist_is_below_the_deterministic_one():
    from auditmatml.theory import screen_shortlist_hp

    rng = np.random.default_rng(0)
    s = np.sort(rng.normal(size=20000))[::-1]
    y = rng.binomial(1, 1 / (1 + np.exp(-(-3 + 2 * s))))
    for n in (100, 300, 1000):
        det, _ = screen_shortlist(y, 4000, n, 0.1)
        hp, _ = screen_shortlist_hp(y, 4000, n, 0.1, delta=0.05)
        assert hp <= det + 1e-9
    assert screen_shortlist_hp(y, 4000, 3000, 0.3)[0] > 0


def test_footing_pilot_controls_fdr_and_removes_an_offset():
    from auditmatml.audit import footing_pilot

    rng = np.random.default_rng(0)
    N, E = 3000, 8
    X = rng.dirichlet(np.ones(E) * 0.3, size=N)
    e_true = rng.normal(0.15, 0.2, size=N)
    shift = np.array([0.15, -0.1, 0.0, 0.05, -0.12, 0.1, 0.0, -0.05])
    pred = e_true + X @ shift + rng.normal(0, 0.02, size=N)
    fdp, size = [], []
    for _ in range(200):
        out = footing_pilot(pred, e_true, X, 100, 200, 0.1, rng)
        fdp.append(out.fdp)
        size.append(len(out.shortlist))
    assert np.mean(fdp) <= 0.1 + 3 * np.std(fdp) / np.sqrt(200)
    assert np.mean(size) > 0


def test_footing_bridge_recovers_a_composition_linear_offset():
    from auditmatml.footing import apply_bridge, footing_bridge

    rng = np.random.default_rng(0)
    els = ["Li", "Na", "O", "S", "Cl"]
    true = {"Li": 0.1, "Na": -0.05, "O": 0.3, "S": -0.2, "Cl": 0.0}
    formulas, et, eb = [], [], []
    for _ in range(2000):
        k = rng.integers(2, 4)
        chosen = rng.choice(els, k, replace=False)
        amounts = rng.integers(1, 4, size=k)
        f = "".join(f"{e}{a}" for e, a in zip(chosen, amounts))
        tot = amounts.sum()
        off = sum(true[e] * a / tot for e, a in zip(chosen, amounts))
        base = rng.normal(-1, 0.5)
        eb.append(base)
        et.append(base + off + rng.normal(0, 0.02) + (rng.random() < 0.05) * rng.normal(0, 1.0))
        formulas.append(f)
    beta, (before, after) = footing_bridge(formulas, et, eb, ridge=1.0)
    assert after < before / 3
    assert all(abs(beta[e] - true[e]) < 0.03 for e in els)
    assert np.allclose(apply_bridge(["Li2O"], beta), [2 / 3 * beta["Li"] + 1 / 3 * beta["O"]])


def test_list_size_dp_matches_monte_carlo_and_lemma_2():
    from auditmatml.theory import list_size_probability, list_size_quantile, simulate_list_sizes

    rng = np.random.default_rng(0)
    K, n, q = 300, 60, 0.1
    # null fraction rising with rank, as a logistic pool does
    g = 1 / (1 + np.exp(-(np.arange(K) - 150) / 40))
    sizes = simulate_list_sizes(g, K, n, q, 4000, rng)
    for S in (1, 60, 120, 180):
        mc = (sizes >= S).mean()
        dp = list_size_probability(g, K, n, q, S)
        assert abs(dp - mc) < 0.03, (S, dp, mc)
    # Poisson mixing agrees with its own Monte Carlo
    sizes_p = simulate_list_sizes(g, K, n, q, 4000, rng, fixed_size=False)
    dp_p = list_size_probability(g, K, n, q, 100, fixed_size=False)
    assert abs(dp_p - (sizes_p >= 100).mean()) < 0.03
    # all-stable pool: the whole test set is certified iff n >= 1/q - 1 (Lemma 2)
    assert abs(list_size_probability(np.zeros(K), K, n, q, K - n) - 1.0) < 1e-9
    assert list_size_probability(np.zeros(K), K, 5, q, 1) == 0.0
    # the quantile is consistent with the probabilities
    S95 = list_size_quantile(g, K, n, q, 0.05)
    assert list_size_probability(g, K, n, q, S95) >= 0.95
    assert S95 == 0 or list_size_probability(g, K, n, q, S95 + 1) < 0.95


def test_randomised_list_dominates_the_deterministic_one_and_choose_screen_is_consistent():
    from auditmatml.theory import choose_screen, simulate_list_sizes

    K, n, q = 300, 60, 0.1
    g = 1 / (1 + np.exp(-(np.arange(K) - 150) / 40))
    det = simulate_list_sizes(g, K, n, q, 3000, np.random.default_rng(0))
    ran = simulate_list_sizes(g, K, n, q, 3000, np.random.default_rng(0), randomised=True)
    assert ran.mean() >= det.mean()
    assert (ran == 0).mean() <= (det == 0).mean()
    # the chosen screen is a grid point at least 2n, with the probability it reports
    rng = np.random.default_rng(1)
    g_pool = np.clip(np.linspace(0.02, 0.6, 3000), 0, 1)
    K_star, p_reach = choose_screen(g_pool, 1200, 67, q, rng)
    assert K_star >= 2 * 67 and 0.0 <= p_reach <= 1.0
    assert K_star in {int(min(max(m * 1200, 134), 3000)) for m in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0)}
    # a pool with no nulls: every candidate is feasible and the largest list wins
    K_all, p_all = choose_screen(np.zeros(3000), 1200, 67, q, rng)
    assert p_all == 1.0 and K_all == 3000


def test_choose_screen_quantile_criterion_is_never_wider_on_a_risky_pool():
    from auditmatml.theory import choose_screen

    g = np.clip(np.linspace(0.0, 0.5, 4000), 0, 1) ** 1.5
    K_mean, _ = choose_screen(g, 1500, 67, 0.1, np.random.default_rng(3))
    K_q20, p = choose_screen(g, 1500, 67, 0.1, np.random.default_rng(3), quantile=0.2)
    assert 0.0 <= p <= 1.0 and K_q20 <= K_mean


def test_mc_list_sizes_matches_simulate_list_sizes_and_infeasible_fallback():
    from auditmatml.theory import choose_screen, mc_list_sizes, simulate_list_sizes

    K, n, q = 320, 55, 0.1
    g = 1 / (1 + np.exp(-(np.arange(K) - 140) / 35))
    for rand in (False, True):
        a = simulate_list_sizes(g, K, n, q, 4000, np.random.default_rng(10), randomised=rand)
        b = mc_list_sizes(g, K, n, q, 4000, np.random.default_rng(11), randomised=rand)
        assert abs(a.mean() - b.mean()) < 3.0
        assert abs((a == 0).mean() - (b == 0).mean()) < 0.03
    # When confidence is unreachable everywhere, choose_screen picks the highest-yield screen, not grid[-1]
    g_cliff = np.where(np.arange(3000) < 150, 0.02, 0.95)
    K_best, p_best = choose_screen(g_cliff, 200, 50, 0.1, np.random.default_rng(12), confidence=0.999, margin=10.0)
    assert p_best < 0.999 and K_best < 600


def test_crn_mc_list_sizes_matches_dp_across_small_and_large_screens():
    from auditmatml.theory import choose_screen_bayesian, list_size_probability, make_screen_crn, mc_list_sizes

    rng = np.random.default_rng(77)
    n, q, B = 40, 0.10, 6000
    for K in (200, 600):  # covers both K <= 8n and K > 8n branches
        g = np.clip(0.02 + 0.30 * (np.arange(K) / K), 0.0, 1.0)
        crn = make_screen_crn(n, K, B, rng)
        sz = mc_list_sizes(g, K, n, q, B, rng, fixed_size=True, randomised=False, crn=crn)
        for S in (1, K // 6, K // 3):
            dp = list_size_probability(g, K, n, q, S, fixed_size=True)
            assert abs((sz >= S).mean() - dp) < 0.025
    # On an all-rich pool with small positive slope, CRN Bayesian choice picks a wide screen cleanly
    g_rich = np.linspace(0.01, 0.08, 5000)
    K_star, ok, p_ne = choose_screen_bayesian(g_rich, 5000, 5000, 80, 0.10, np.random.default_rng(9), draws=250)
    assert ok and p_ne > 0.99 and K_star == 5000
