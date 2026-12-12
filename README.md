# Trustworthy materials discovery from machine learning at a fraction of ab initio cost

Can Polat¹, Mustafa Kurban²˒³, Erchin Serpedin¹ and Hasan Kurban⁴

1. Department of Electrical and Computer Engineering, Texas A&M University, College Station, Texas, USA
2. Department of Electrical and Computer Engineering, Texas A&M University at Qatar, Doha, Qatar
3. Department of Prosthetics and Orthotics, Ankara University, Ankara, Turkey
4. College of Science and Engineering, Hamad Bin Khalifa University, Doha, Qatar

[AuditMatML project repository](https://github.com/KurbanIntelligenceLab/AuditMatML)

## Abstract

Machine learning now ranks millions of candidate materials and molecules, outpacing ab initio verification. Yet accurate rankings alone cannot determine how to allocate a limited verification budget while controlling false discoveries. Here we introduce AuditMatML, an adaptive conformal framework combining pilot-guided screening with a fresh target-pool audit to control the false discovery rate (FDR). Across an evaluation spanning 1.27 million candidate entries in crystals, catalysts, frameworks, molecules and proteins, AuditMatML achieved state-of-the-art performance in comparison with ten alternatives, attaining the highest mean certified recall among FDR-controlling procedures and reaching 97.7–100% of empirical oracle-screen recall. By accounting for competing crystal phases and differences in energy references, AuditMatML connects statistical error control to reliable stability assessment. In a campaign evaluating crystal structures predicted by GNoME, AuditMatML confirmed 335 previously unverified stable crystals versus 21 for historical-prior screening, with the audit accounting for 17% of total audit-and-verification compute, enabling reliable AI-driven discovery.

## Install and test

From the project root with Python 3.12 or newer, create a virtual environment and install the package.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[dev]'
auditmatml --help
python -m pytest -q -rs tests
```

The code checkout includes the archived prospective campaign. Two integration tests additionally require the [benchmark inputs](experiments/README.md). The software exposes one Python package and one command, both named `auditmatml`.

## Try a small simulation

Create an example pool with a score and a binary label. The simulation estimates the shortlist size and false discovery rate over repeated audits.

```sh
python -c 'print("s,y"); [print(f"{i},{int(i>800)}") for i in range(1000)]' > /tmp/auditmatml-pool.csv
auditmatml simulate /tmp/auditmatml-pool.csv --score s --label y --labels 50 --draws 2
```

## Repository guide

| Path | Purpose |
|---|---|
| `src/auditmatml/` | Selection, audit designs, benchmark evaluation, hull calculations and command line |
| [experiments](experiments/README.md) | Input preparation, benchmark evaluation and reproducibility commands |
| [results](results/README.md) | Numerical records, archived structures and checksums |
| `dft/` | Reference data, campaign registration and Quantum ESPRESSO drivers |
| `data/dft_holdout.csv` | Chemical systems excluded from retrospective evaluation |
| `tests/` | Statistical, physical, interface and replay checks |

## Citation

```bibtex
@unpublished{polat_auditmatml,
  author = {Polat, Can and Kurban, Mustafa and Serpedin, Erchin and Kurban, Hasan},
  title = {Trustworthy materials discovery from machine learning at a fraction of ab initio cost},
  note = {Submitted manuscript},
  url = {https://github.com/KurbanIntelligenceLab/AuditMatML}
}
```
