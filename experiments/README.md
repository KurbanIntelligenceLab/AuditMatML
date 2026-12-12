# Reproducing AuditMatML

Run the commands from the repository root after installation. Keep saved evidence intact by directing new output to `runs/` or working in a separate copy.

## Prepared inputs

The separate `AuditMatML-inputs.zip` contains 28 prepared files. Place it beside the repository and verify the archive before extraction.

```sh
echo '5a9235ab225e694bfab38110f603af8b6e9185ecc42beedbf721bc239dec6faa  ../AuditMatML-inputs.zip' | shasum -a 256 -c - &&
python -m zipfile -e ../AuditMatML-inputs.zip .
python -m pytest -q -rs tests
```

The archive restores benchmark inputs under `data/` and a compressed GBRV distribution under `dft/pseudo/`. The five functional Matbench tasks use exfoliation energy, phonons, dielectric response, shear modulus and bulk modulus. ProteinGym uses the two pool archives, substitution and indel metadata, and indel scores.

## Check split generation

```sh
AUDITBENCH_MANIFESTS_ONLY=1 python experiments/applications/run_auditbench.py 200 runs/manifests
for f in split_manifest.csv leakage_cards.json croissant.json; do
    cmp "results/auditbench/$f" "runs/manifests/$f" || exit 1
done
```

## Evaluate the prepared benchmarks

These commands run the scientific evaluations and can require substantial compute.

```sh
python experiments/applications/run_auditbench.py 200 runs/auditbench --workers 4
python experiments/applications/crystal_screen_sweep.py --draws 400 --workers 4 --out-dir runs/crystal_sweep
python experiments/applications/matbench_functional.py 500 runs/functional
```

The sweep compares 16 procedures across nested pools. For the nine-procedure comparison, select the FDR-controlled procedures excluding `auditmatml_hybrid`, use the four full held-out pools, and weight them equally. The sweep reads the archived QE structures and performs no live relaxation.

In a separate copy, run `python experiments/pooled_score.py` for supervised and unsupervised ranking comparisons or `python experiments/sim_validity.py` for the fixed-pool stress test. These scripts write to their original result paths.

## Raw sources and live calculations

The prepared inputs support evaluation. Rebuilding the inputs with `prepare_new_benchmarks.py` also requires external datasets and pretrained weights. See the source-specific loaders for their expected paths. Rebuilding the [GNoME cohort](../dft/challenge/registration.json) requires the original summary and structure archive identified by the frozen registration.

Use `python -m pytest -q tests/test_prospective_challenge.py -k offline_structure_replay` to check the archived campaign. The scripts in `dft/challenge/` can overwrite records. Run them only in a separate research checkout. A live campaign requires the original registration ancestry, a Quantum ESPRESSO installation with MPI, and extracted pseudopotentials. Set `AUDIT_QE_BIN` and `AUDIT_PSEUDO_DIR` to the corresponding directories. A new repository with independent history cannot satisfy the original ancestry check.
