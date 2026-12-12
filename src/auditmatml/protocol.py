"""One campaign round, end to end, on any pool of candidates.

Inputs are a pool (formulas and consensus predicted formation energies), a
reference hull of everything already known by DFT, and a `relax` callback that
returns DFT formation energies for the structures it is asked to compute. The
round: pool-aware score, pilot (or a design model from earlier labelled data),
screen size and feasibility of the tolerance from the law of the certified list
under that model (finite-sample Theorem 4), fixed-size uniform audit inside the
screen with whole systems relaxed, selection on the own-system label with
randomised conformal p-values (Proposition 7), FDP envelope over every cut. Every design quantity is fixed before the main
draw, so the per-round guarantee is Corollary 1.
"""

from dataclasses import dataclass, field

import numpy as np

from .designs import (
    choose_pilot_size,
    log_rank_fit,
    monotone_logit_rank_fit,
    population_threshold,
    screen_design,
    stratified_pilot,
    tail_probe_rule,
    uniform_design,
)
from .fdp_bound import Envelope, fdp_bound, focused_bh
from .hull import ReferenceHull, _subsystems, chemsys, pool_aware_score
from .selection import conformal_bh, wcs
from .theory import (
    choose_screen,
    choose_screen_bayesian,
    list_size_probability,
    list_size_quantile,
    make_screen_crn,
    screen_shortlist,
)


@dataclass
class CampaignRound:
    level: float
    screen_size: int
    pilot: np.ndarray
    audited: np.ndarray
    relaxed: np.ndarray
    dft_e_form: dict
    certified: np.ndarray
    test: np.ndarray
    pvalues: np.ndarray
    evalues: np.ndarray
    bound_cuts: np.ndarray
    bound_fdp: np.ndarray
    free_discoveries: np.ndarray
    reference_after: ReferenceHull = field(repr=False)
    p_reach: float = float("nan")  # P(list >= margin floors at the chosen level) under the pilot model
    forecast_95: int = 0  # list size reached with probability 0.95 if the pilot model were exact (a planning forecast, not a guarantee)
    one_per_system: np.ndarray = None  # certified list with one structure per chemical system (Focused BH)


def own_system_labels(ref, formulas, dft_e_form, ids, subsystem_closure=False):
    """Stable (1) or not (0) against the reference plus the DFT energies of the
    unit's own chemical system (or all subsets of its chemical system when
    `subsystem_closure=True`), for units whose closure is fully relaxed."""
    from pymatgen.analysis.phase_diagram import PhaseDiagram
    from pymatgen.core import Composition
    from pymatgen.entries.computed_entries import ComputedEntry

    systems = {}
    for i in ids:
        systems.setdefault(chemsys(formulas[i]), []).append(i)
    known_by_system = {}
    for i in dft_e_form:
        known_by_system.setdefault(chemsys(formulas[i]), []).append(i)
    out = {}
    for system, members in systems.items():
        # every DFT-known unit in the closure enters the hull, never supersets
        extra = []
        sub_iter = _subsystems(system) if subsystem_closure else (system,)
        for sub in sub_iter:
            for i in known_by_system.get(sub, []):
                comp = Composition(formulas[i])
                extra.append(ComputedEntry(comp, dft_e_form[i] * comp.num_atoms))
        pd_ = PhaseDiagram(ref.entries_for(system) + extra)
        for i in members:
            comp = Composition(formulas[i])
            entry = ComputedEntry(comp, dft_e_form[i] * comp.num_atoms)
            out[i] = int(pd_.get_e_above_hull(entry, allow_negative=True) <= 1e-6)
    return out


def _system_members(formulas):
    systems = np.array([chemsys(f) for f in formulas])
    members = {}
    for i, sys_ in enumerate(systems):
        members.setdefault(sys_, []).append(i)
    return systems, members


def run_round(formulas, pred_e_form, ref, relax, n_labels, q_max, rng, levels=(0.1, 0.2),
              pilot_share=0.18, max_pilot=25, min_compression=6.5, tail_probe=4, min_nonempty=0.15,
              sys_power=0.5, boot=20, margin=2.0, delta=0.05, envelope_draws=1000, feasibility="exact",
              confidence=0.8, screen="bayesian", draw="fixed", randomise=True, design_model=None,
              screen_draws=250, subsystem_closure=False):
    """One campaign round. Every design quantity is fixed before the main draw:

    screen="bayesian": scale-free log-quantile stratified pilot, clipped monotone
      Bayesian logit-rank working model, and direct posterior expected-shortlist
      maximisation over a dense budget+plug-in screen grid, keeping the primary
      tolerance when P(non-empty) >= min_nonempty.
    screen="law": legacy law rule choosing K among multiples of k-hat when
      P(list >= margin granularity floors) >= confidence.
    screen="double": K = 2 k-hat with feasibility="exact" or "bootstrap".
    draw="fixed": a uniform random subset of exactly n units of the screen;
      draw="poisson": each unit independently at rate n / K.
    randomise: certify with the randomised conformal p-values of Proposition 7,
      whose list contains the deterministic one.
    design_model: P(stable | unit) for every unit of the pool from earlier
      labelled data, such as `designs.carried_model` on the previous round's
      labels; when given no pilot is drawn and every label goes to the main audit.
    """
    formulas = list(formulas)
    pred_e_form = np.asarray(pred_e_form, float)
    N = len(formulas)
    systems, members = _system_members(formulas)
    s = -pool_aware_score(ref, formulas, pred_e_form)
    span = np.ptp(s)
    s = s + (span if span > 0 else 1.0) * 1e-11 * rng.standard_normal(N)
    dft = {}

    def _closure_members(ids):
        if not subsystem_closure:
            return {j for i in ids for j in members[systems[i]]}
        out_ids = set()
        for sys_ in {systems[i] for i in ids}:
            for sub in _subsystems(sys_):
                out_ids.update(members.get(sub, ()))
        return out_ids

    def relax_systems(ids):
        cl = _closure_members(ids)
        want = sorted(cl - set(dft))
        if want:
            for j, e in zip(want, relax(want)):
                dft[j] = float(e)
        return np.array(sorted(cl), dtype=int)

    cand_levels = [l for l in levels if l >= q_max] or [max(levels)]
    post_fn = None
    level, K, p_reach = None, None, float("nan")
    if design_model is not None:
        pilot = np.zeros(0, dtype=int)
        rest = np.arange(N)
        n_main = min(int(n_labels), max(N - 1, 1))
        m_hat = np.asarray(design_model, float)
        boots = [m_hat]
    else:
        q0 = min(cand_levels)
        if screen == "bayesian" and min_compression > 0 and N > n_labels and N <= min_compression * n_labels:
            pilot = np.zeros(0, dtype=int)
            rest = np.arange(N)
            n_main = min(int(n_labels), max(N - 1, 1))
            m_hat = np.full(N, 1.0 - q0 / 2.0)
            boots = [m_hat]
            level, K, p_reach = q0, N, 1.0
        else:
            stopped_tail = False
            if screen == "bayesian":
                n_pilot = min(choose_pilot_size(N, n_labels, q0, pilot_share=pilot_share, max_pilot=max_pilot), max(1, N - 2))
                cand = stratified_pilot(s, n_pilot, rng, u0=0.03, systems=systems, sys_power=sys_power)
                k_max, min_pos = tail_probe_rule(q0, max_probe=tail_probe)
                if k_max > 0 and len(cand) > k_max:
                    queried = []
                    pos = 0
                    for step, idx_c in enumerate(cand[::-1][:k_max], start=1):
                        relax_systems([int(idx_c)])
                        yi = own_system_labels(ref, formulas, dft, [int(idx_c)], subsystem_closure=subsystem_closure)[int(idx_c)]
                        queried.append(int(idx_c))
                        pos += int(yi)
                        rem = k_max - step
                        if pos >= min_pos:
                            stopped_tail = True
                            break
                        if pos + rem < min_pos:
                            break
                if stopped_tail:
                    pilot = np.array(queried, dtype=int)
                else:
                    pilot = cand
                    relax_systems(pilot)
            else:
                lo_p = min(10, max(1, n_labels // 3))
                hi_p = min(N // 2, max(1, min(n_labels // 2, N - 2)))
                n_pilot = int(np.clip(round(pilot_share * n_labels), lo_p, hi_p))
                rank = np.argsort(np.argsort(-s, kind="stable"))
                n_top = max(N // 10, n_pilot)
                weight = np.where(rank < n_top, 0.75 / n_top, 0.25 / max(N - n_top, 1))
                pilot = rng.choice(N, size=n_pilot, replace=False, p=weight / weight.sum())
                relax_systems(pilot)
            y_pilot = own_system_labels(ref, formulas, dft, pilot, subsystem_closure=subsystem_closure)
            yp = np.array([y_pilot[i] for i in pilot])
            rest = np.setdiff1d(np.arange(N), pilot)
            n_main = min(int(n_labels - len(pilot)), max(len(rest) - 1, 1))
            if stopped_tail:
                m_hat = np.full(len(rest), float(yp.mean()))
                boots = [m_hat]
                level, K, p_reach = q0, len(rest), 1.0
            else:
                fit = monotone_logit_rank_fit(s, s[pilot], yp)
                m_hat = fit(s[rest])
                post_fn = fit.posterior_null_fn if screen == "bayesian" else None
                if yp.min() == yp.max() and screen != "bayesian":
                    m_hat = np.full(len(rest), (yp.sum() + 0.5) / (len(yp) + 1.0))
                    boots = [m_hat]
                elif feasibility == "bootstrap":
                    boots = []
                    for _ in range(boot):
                        idx = rng.choice(len(pilot), size=len(pilot), replace=True)
                        if yp[idx].min() < yp[idx].max():
                            boots.append(log_rank_fit(s, s[pilot][idx], yp[idx])(s[rest]))
                    boots = boots or [m_hat]
                else:
                    boots = [m_hat]

    # feasibility: smallest level at or above the tolerance that is reachable
    order = np.argsort(-s[rest], kind="stable")
    if level is None:
        g_eval = post_fn(s[rest][order], screen_draws, rng) if post_fn is not None else (1.0 - m_hat[order])
        crn = make_screen_crn(n_main, len(rest), screen_draws, rng) if (screen == "bayesian" and draw == "fixed") else None
        K_q, p_last = min(len(rest), max(2 * n_main, n_main + 1)), 0.0
        for q in cand_levels:
            k, _ = population_threshold(s[rest], m_hat, uniform_design(len(rest), n_main), q)
            if screen == "bayesian":
                trim = 0.20 if design_model is not None else 0.0
                K_q, ok, p_reach = choose_screen_bayesian(
                    g_eval, len(rest), k, n_main, q, rng, draws=screen_draws, min_nonempty=min_nonempty,
                    trim_hi=trim, fixed_size=(draw == "fixed"), randomised=randomise, crn=crn,
                )
                if len(cand_levels) == 1:
                    ok = True
            elif screen == "law":
                K_q, p_reach = choose_screen(1 - m_hat[order], k, n_main, q, rng, draws=screen_draws, margin=margin,
                                             confidence=confidence, fixed_size=(draw == "fixed"), randomised=randomise,
                                             quantile=0.2 if design_model is not None else None)
                ok = p_reach >= confidence
            else:
                K_q = min(len(rest), max(2 * k, min(2 * n_main, len(rest))))
                floor = (K_q - n_main) / (q * (n_main + 1))
                if feasibility == "exact":
                    p_reach = list_size_probability(1 - m_hat[order], K_q, n_main, q, int(np.ceil(margin * floor)))
                    ok = p_reach >= confidence
                else:
                    preds = [screen_shortlist(b[order], K_q, n_main, q)[0] for b in boots]
                    p_reach = float(np.mean([pr >= margin * floor for pr in preds]))
                    ok = np.quantile(preds, 0.2) >= margin * floor
            p_last = p_reach
            if ok:
                level, K = q, K_q
                break
        if level is None:
            level, K, p_reach = cand_levels[-1], K_q, p_last
    forecast_95 = list_size_quantile(1 - m_hat[order], K, n_main, level, 0.05)

    # main audit: uniform inside the screen, whole systems relaxed
    pi = screen_design(s[rest], K, n_main)
    pool = rest[pi > 0]
    if draw == "fixed":
        d = np.zeros(len(pool), bool)
        d[rng.choice(len(pool), size=min(n_main, len(pool)), replace=False)] = True
    else:
        d = rng.uniform(size=len(pool)) < n_main / K
    audited, test = pool[d], pool[~d]
    relax_systems(audited)
    relaxed = np.array(sorted(dft), dtype=int)  # pilot and audit systems together
    y_aud = own_system_labels(ref, formulas, dft, audited, subsystem_closure=subsystem_closure)
    ya = np.array([y_aud[i] for i in audited])
    big = 2 * np.abs(s).max() + 1
    # deterministic p-values for the envelope and the one-per-system list
    res = wcs(big * ya - s[audited], np.ones(len(audited)), -s[test], np.ones(len(test)), level)
    if randomise:
        sel, _ = conformal_bh(big * ya - s[audited], -s[test], level, rng.uniform(size=len(test)))
    else:
        sel = res.selected
    selected = test[sel]
    # test units whose system was relaxed through an audited mate have known
    # labels: the unstable ones are withdrawn, which only lowers the FDP
    known = own_system_labels(ref, formulas, dft, [i for i in selected if i in dft], subsystem_closure=subsystem_closure)
    certified = np.array([i for i in selected if known.get(i, 1) == 1], dtype=int)

    # one structure per chemical system, certified at the same level (Focused BH)
    one = test[focused_bh(res.pvalues, systems[test], s[test], level)]
    known_one = own_system_labels(ref, formulas, dft, [i for i in one if i in dft], subsystem_closure=subsystem_closure)
    one_per_system = np.array([i for i in one if known_one.get(i, 1) == 1], dtype=int)

    env = Envelope(len(audited), len(test), delta=delta, B=envelope_draws, rng=rng)
    cuts_t, cuts_R, bound = fdp_bound(res.pvalues, env)

    # free discoveries among everything relaxed, and the reference for the next round
    y_relaxed = own_system_labels(ref, formulas, dft, relaxed, subsystem_closure=subsystem_closure)
    free = np.array([i for i in relaxed if y_relaxed[i] and i not in set(certified)], dtype=int)
    ref_after = ReferenceHull([], [])
    ref_after.by_system = {k: list(v) for k, v in ref.by_system.items()}
    from pymatgen.core import Composition

    for i, e in dft.items():
        comp = Composition(formulas[i])
        ref_after.by_system.setdefault(systems[i], []).append((comp, e * comp.num_atoms))
    return CampaignRound(level, int(K), pilot, audited, relaxed, dict(dft), certified, test,
                         res.pvalues, res.evalues, cuts_R, bound, free, ref_after,
                         float(p_reach), int(forecast_95), one_per_system)


def retract(formulas, dft_e_form, certified, reference):
    """Certified units beaten by DFT the campaign now holds, against `reference`."""
    e = reference.e_above_hull([formulas[i] for i in certified], [dft_e_form[i] for i in certified])
    return certified[e > 1e-6]
