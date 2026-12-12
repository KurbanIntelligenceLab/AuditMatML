"""One audit round: draw the labels a design asks for, then run WCS on the rest."""

from dataclasses import dataclass

import numpy as np

from .designs import (
    draw_poisson,
    isotonic_fit,
    neyman_design,
    population_threshold,
    screen_design,
    uniform_design,
)
from .selection import binary_scores, wcs, weighted_bh


@dataclass
class AuditOutcome:
    audited: np.ndarray
    shortlist: np.ndarray
    n_audit_hits: int
    n_true_shortlist: int
    test: np.ndarray = None
    evalues: np.ndarray = None
    pvalues: np.ndarray = None

    @property
    def fdp(self):
        return 1 - self.n_true_shortlist / max(len(self.shortlist), 1) if len(self.shortlist) else 0.0

    @property
    def discoveries(self):
        return self.n_audit_hits + self.n_true_shortlist


def audit_select(s, y, pi, q, rng, prune="dtm", draw=draw_poisson):
    """Audit with probabilities pi, select among unaudited units with pi > 0.

    Units with pi = 0 are outside the pool: no exchange with the calibration set
    exists for them, so they are never test units. Scores s and pi must be fixed
    before the draw; y on unaudited units is read only to score the outcome.
    """
    pool = np.nonzero(pi > 0)[0]
    d = draw(pi[pool], rng)
    cal, test = pool[d], pool[~d]
    w = (1 - pi) / np.where(pi > 0, pi, 1)
    v_cal, _ = binary_scores(s[cal], y[cal]) if len(cal) else (np.zeros(0), None)
    if len(cal) == 0 or len(test) == 0 or w[cal].sum() == 0:
        return AuditOutcome(cal, np.zeros(0, dtype=int), int(y[cal].sum()), 0)
    # one clipping constant for calibration and test, set by the pool
    big = 2 * np.abs(s).max() + 1
    v_cal = big * y[cal] - s[cal]
    evalues, pvalues = None, None
    if prune == "wbh":
        # BH on the weighted p-values: no pruning loss, no finite-sample guarantee
        selected, _ = weighted_bh(v_cal, w[cal], -s[test], w[test], q)
    else:
        res = wcs(v_cal, w[cal], -s[test], w[test], q, prune=prune, rng=rng)
        selected, evalues, pvalues = res.selected, res.evalues, res.pvalues
    shortlist = test[selected]
    return AuditOutcome(cal, shortlist, int(y[cal].sum()), int(y[shortlist].sum()), test, evalues, pvalues)


def two_stage(
    s, y, n_pilot, n_main, q, rng, design="neyman", top_fraction=0.1, top_share=0.75, prune="dtm"
):
    """Pilot with labels, then a Neyman audit of the remaining units.

    The pilot leans towards high scores. It depends on s alone, so an unweighted
    fit of P(Y=1 | s) on it is consistent. Pilot units leave the pool. Validity
    of the second stage is Corollary 1 and does not use the pilot's law.
    """
    N = len(s)
    rank = np.argsort(np.argsort(-s))
    n_top = int(top_fraction * N)
    weight = np.where(rank < n_top, top_share / n_top, (1 - top_share) / (N - n_top))
    pilot = rng.choice(N, size=n_pilot, replace=False, p=weight)
    fit = isotonic_fit(s[pilot], y[pilot])
    rest = np.setdiff1d(np.arange(N), pilot)
    s_rest, m_rest = s[rest], fit(s[rest])
    if design == "neyman":
        pi = neyman_design(s_rest, m_rest, n_main, q)
    else:
        k, _ = population_threshold(s_rest, m_rest, uniform_design(len(rest), n_main), q)
        pi = screen_design(s_rest, max(2 * k, 2 * n_main), n_main)
    out = audit_select(s[rest], y[rest], pi, q, rng, prune=prune)
    return AuditOutcome(
        np.concatenate([pilot, rest[out.audited]]),
        rest[out.shortlist],
        int(y[pilot].sum()) + out.n_audit_hits,
        out.n_true_shortlist,
    )


def greedy_hits(s, y, budget):
    """DFT on the top scores: confirmed discoveries with no certification step."""
    return int(y[np.argsort(-s)[:budget]].sum())


def choose_design(s, m_hat, n, q, rng, candidates, reps=4, prune="dtm", quantile=None):
    """Pick the candidate design with the largest simulated shortlist under m_hat.

    With quantile set, the criterion is that quantile of the simulated sizes
    instead of the mean, which penalises designs that often return nothing.

    Labels are drawn from the working model, never read from the pool, so the
    choice is a function of the pilot alone and Corollary 1 covers the audit.
    """
    best, best_size = None, -1.0
    for name, pi in candidates.items():
        sizes = []
        for _ in range(reps):
            fake = rng.binomial(1, m_hat)
            sizes.append(len(audit_select(s, fake, pi, q, rng, prune=prune).shortlist))
        score = float(np.mean(sizes) if quantile is None else np.quantile(sizes, quantile))
        if score > best_size:
            best, best_size = name, score
    return best, best_size


def pilot_then_chosen(s, y, n_pilot, n_main, q, rng, multiples=(2, 3, 5), gammas=(0.0, 0.5, 1.0),
                      top_fraction=0.1, top_share=0.75, prune="dtm", reps=6, fit_fn=isotonic_fit,
                      quantile=None):
    """Pilot, fit m_hat, choose (K, gamma) by simulation, audit the remainder."""
    from .designs import tilted_screen

    N = len(s)
    rank = np.argsort(np.argsort(-s))
    n_top = int(top_fraction * N)
    weight = np.where(rank < n_top, top_share / n_top, (1 - top_share) / (N - n_top))
    pilot = rng.choice(N, size=n_pilot, replace=False, p=weight)
    fit = fit_fn(s[pilot], y[pilot])
    rest = np.setdiff1d(np.arange(N), pilot)
    s_rest, m_rest = s[rest], fit(s[rest])
    k, _ = population_threshold(s_rest, m_rest, uniform_design(len(rest), n_main), q)
    sizes = sorted({max(int(mult * k), 2 * n_main) for mult in multiples} | {4 * n_main, 8 * n_main})
    candidates = {}
    for K in sizes:
        for g in gammas:
            candidates[(K, g)] = tilted_screen(s_rest, m_rest, K, n_main, g)
    choice, _ = choose_design(
        s_rest, m_rest, n_main, q, rng, candidates, reps=reps, prune=prune, quantile=quantile
    )
    out = audit_select(s_rest, y[rest], candidates[choice], q, rng, prune=prune)
    return AuditOutcome(
        np.concatenate([pilot, rest[out.audited]]),
        rest[out.shortlist],
        int(y[pilot].sum()) + out.n_audit_hits,
        out.n_true_shortlist,
    ), choice, int(k)


def composition_matrix(formulas):
    """Atomic fractions, one column per element present in any formula."""
    from pymatgen.core import Composition

    fr = [Composition(f).fractional_composition.get_el_amt_dict() for f in formulas]
    els = sorted({e for d in fr for e in d})
    col = {e: j for j, e in enumerate(els)}
    X = np.zeros((len(fr), len(els)))
    for i, d in enumerate(fr):
        for e, x in d.items():
            X[i, col[e]] = x
    return X, els


def _ridge_cv(A, r, grid=(0.01, 0.1, 1.0, 10.0)):
    """Ridge penalty with the smallest leave-one-out error (closed form)."""
    best, best_err = grid[0], np.inf
    for lam in grid:
        H = A @ np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T)
        loo = (r - H @ r) / np.clip(1 - np.diag(H), 1e-6, None)
        if (err := np.mean(loo**2)) < best_err:
            best, best_err = lam, err
    return best, best_err


def footing_pilot(pred, e_true, X, n_pilot, n_main, q, rng, top_fraction=0.2, ridge="cv", design="uniform",
                  prune="dtm"):
    """Pilot labels fit a per-element offset of the predicted energy above hull; the
    corrected score is frozen and the remaining units are audited with a screen.

    The pilot is drawn from the top_fraction of units by the uncorrected score, where
    the offset matters for selection. Pilot units leave the pool and the corrected
    score and the design depend on pilot labels only, so validity of the second stage
    is Corollary 1. The offset solves a ridge problem on the residual pred - e_true.
    """
    N = len(pred)
    top = np.argsort(pred)[: max(int(top_fraction * N), n_pilot)]
    pilot = rng.choice(top, size=n_pilot, replace=False)
    Xp, r = X[pilot], pred[pilot] - e_true[pilot]
    used = Xp.sum(axis=0) > 0
    beta = np.zeros(X.shape[1])
    A = Xp[:, used]
    if ridge == "cv":
        lam, err = _ridge_cv(A, r)
        # keep the offset only when it predicts the residual better than its mean
        if err >= np.mean((r - r.mean()) ** 2):
            lam = np.inf
    else:
        lam = ridge
    if np.isfinite(lam):
        beta[used] = np.linalg.solve(A.T @ A + lam * np.eye(used.sum()), A.T @ r)
    s = -(pred - X @ beta)
    y = (e_true <= 0).astype(int)
    rest = np.setdiff1d(np.arange(N), pilot)
    s_rest = s[rest]
    if design == "screen":
        m_rest = isotonic_fit(s[pilot], y[pilot])(s_rest)
        k, _ = population_threshold(s_rest, m_rest, uniform_design(len(rest), n_main), q)
        pi = screen_design(s_rest, max(2 * k, 2 * n_main), n_main)
    else:
        pi = uniform_design(len(rest), n_main)
    out = audit_select(s_rest, y[rest], pi, q, rng, prune=prune)
    return AuditOutcome(
        np.concatenate([pilot, rest[out.audited]]),
        rest[out.shortlist],
        int(y[pilot].sum()) + out.n_audit_hits,
        out.n_true_shortlist,
    )
