# Numerical evidence

| Records | Interpretation |
|---|---|
| `auditbench/` | Frozen split definitions, leakage checks, model report cards, method comparisons, budget and threshold sensitivity, assay escalation and verification cost |
| `applications/` | Calibration transfers, crystal yield curves, functional properties and protein assays |
| `crystal_sweep/` | Training comparisons, held-out screening, paired per-seed results and retrospective replay on archived QE labels |
| `challenge/` | Original locked lists, verification plan, per-candidate outcomes, costs and relaxed structures |
| `pooled/` | Cross-repository supervised ranking, median consensus and lower confidence bound scores, including individual draws |
| `scaling/` | GNoME matching and WBM budget comparisons |
| `restricted_hull.csv` | Twelve archived candidate IDs, historical restricted-hull labels and full MP/WBM hull distances in eV per atom |
| `sim_validity.csv`, `theory_check.csv` | Fixed-pool stress tests and predicted versus simulated shortlist sizes |
| Other top-level CSV files | Energy alignment, distribution shift and competing-phase closure |

The original four-arm campaign and retrospective replays answer different questions. Use `challenge/` for the registered comparison. The frozen registration preserves original callable identifiers. The resolver recognizes those four identifiers within the current package.

The pooled records, the 50- and 500-label WBM results and the fixed-pool stress study came from source revision `9c9c592246004b2235555e89fe8ab8bb1ac09b3d`. The restricted-hull record joins that revision’s twelve verification IDs and labels with `e_hull_mp_plus_all` in the WBM input archive.

The manifest records the size and SHA-256 of the shipped numerical evidence and reference inputs. Paths are relative to the repository root. The separate inputs can be checked after extraction.
