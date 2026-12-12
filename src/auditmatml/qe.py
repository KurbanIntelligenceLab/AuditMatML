"""Quantum ESPRESSO relaxations for the prospective campaign.

GBRV PBE ultrasoft pseudopotentials (40 / 200 Ry), Marzari-Vanderbilt smearing,
k-points from a density, vc-relax. Energies are per atom in eV. Formation
energies are taken against elemental references computed the same way, so the
hull is self-consistent on this footing.
"""

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import time
from pathlib import Path


def _default_qe_bin():
    env = os.environ.get("AUDIT_QE_BIN") or os.environ.get("QE_BIN")
    if env:
        p = Path(env).expanduser()
        return p.parent if p.is_file() else p
    binary = shutil.which("pw.x")
    return Path(binary).resolve().parent if binary else Path.home() / "micromamba" / "envs" / "qe" / "bin"


def _default_pseudo_dir():
    env = os.environ.get("AUDIT_PSEUDO_DIR") or os.environ.get("PSEUDO_DIR")
    if env:
        return Path(env).expanduser()
    return Path.cwd() / "dft" / "pseudo" / "gbrv"


QE_BIN = _default_qe_bin()
PSEUDO_DIR = _default_pseudo_dir()
RY = 13.605693122994


def pseudo_file(symbol):
    hits = sorted(PSEUDO_DIR.glob(f"{symbol.lower()}_pbe*.UPF"))
    if not hits:
        raise FileNotFoundError(f"no GBRV pseudopotential for {symbol}")
    return hits[-1].name


def kgrid(structure, spacing=0.3):
    """Monkhorst-Pack grid from a reciprocal-space spacing in 1/Angstrom (2 pi included)."""
    rec = structure.lattice.reciprocal_lattice.abc
    return [max(1, int(math.ceil(b / spacing))) for b in rec]


def nk_pools(nproc):
    """Largest k-point pool count in {4, 3, 2, 1} dividing `nproc`."""
    nproc = max(1, int(nproc))
    for k in (4, 3, 2, 1):
        if k <= nproc and (nproc % k == 0):
            return k
    return 1


def pseudo_sha256(symbol):
    p = PSEUDO_DIR / pseudo_file(symbol)
    return hashlib.sha256(p.read_bytes()).hexdigest()


def pw_input(
    structure,
    prefix,
    calc="vc-relax",
    ecutwfc=40,
    ecutrho=200,
    magnetic=False,
    tight=False,
    nstep=None,
    mixing_beta=0.4,
    electron_maxstep=200,
    mixing_mode=None,
):
    species = sorted({str(s.specie) for s in structure})
    max_steps = int(nstep) if nstep is not None else (80 if tight else 60)
    lines = [
        "&CONTROL", f"  calculation='{calc}'", f"  prefix='{prefix}'", "  pseudo_dir='./pseudo'",
        "  outdir='./tmp'", "  tprnfor=.true.", "  tstress=.true.",
        "  etot_conv_thr=1e-4" if tight else "  etot_conv_thr=1e-3", "  forc_conv_thr=1e-3" if tight else "  forc_conv_thr=5e-3",
        "  disk_io='low'", f"  nstep={max_steps}", "/",
        "&SYSTEM", "  ibrav=0", f"  nat={len(structure)}", f"  ntyp={len(species)}",
        f"  ecutwfc={ecutwfc}", f"  ecutrho={ecutrho}", "  occupations='smearing'", "  smearing='mv'", "  degauss=0.01",
    ]
    if magnetic:
        lines += ["  nspin=2"] + [f"  starting_magnetization({i + 1})=0.5" for i in range(len(species))]
    elec_lines = [
        "&ELECTRONS",
        "  conv_thr=1e-8" if tight else "  conv_thr=1e-6",
        f"  mixing_beta={mixing_beta}",
        f"  electron_maxstep={int(electron_maxstep)}",
    ]
    if mixing_mode is not None:
        elec_lines.append(f"  mixing_mode='{mixing_mode}'")
    elec_lines.append("/")
    lines += ["/"] + elec_lines + ["&IONS", "/", "&CELL", "  press_conv_thr=0.5" if tight else "  press_conv_thr=1.0", "/", "ATOMIC_SPECIES"]
    from pymatgen.core import Element

    for sp in species:
        lines.append(f"  {sp} {Element(sp).atomic_mass:.4f} {pseudo_file(sp)}")
    lines.append("CELL_PARAMETERS angstrom")
    for v in structure.lattice.matrix:
        lines.append(f"  {v[0]:.8f} {v[1]:.8f} {v[2]:.8f}")
    lines.append("ATOMIC_POSITIONS crystal")
    for site in structure:
        f = site.frac_coords
        lines.append(f"  {site.specie} {f[0]:.8f} {f[1]:.8f} {f[2]:.8f}")
    k = kgrid(structure, 0.2 if tight else 0.3)
    lines.append("K_POINTS automatic")
    lines.append(f"  {k[0]} {k[1]} {k[2]} 0 0 0")
    return "\n".join(lines) + "\n"


def parse_final_energy(text, require_converged=True):
    """Final total energy in eV from a Quantum ESPRESSO output."""
    if require_converged:
        if "JOB DONE." not in text:
            raise RuntimeError("QE run did not complete cleanly (missing 'JOB DONE.')")
        if "convergence NOT achieved" in text:
            raise RuntimeError("electronic SCF convergence was not achieved")
        low = text.lower()
        if "bfgs" in low and "end of bfgs geometry optimization" not in low:
            raise RuntimeError("BFGS geometry optimization did not converge within nstep")
    hits = re.findall(r"^!\s+total energy\s+=\s+(-?\d+\.\d+)\s+Ry", text, flags=re.M)
    if not hits:
        raise RuntimeError("no converged energy in output")
    return float(hits[-1]) * RY


def parse_relaxed_structure(text, fallback_structure=None):
    """Parse the last CELL_PARAMETERS (angstrom) and ATOMIC_POSITIONS (crystal) block from pw.out."""
    from pymatgen.core import Lattice, Structure

    nat = len(fallback_structure) if fallback_structure is not None else None
    cell_matches = list(re.finditer(r"CELL_PARAMETERS\s*\(\s*angstrom\s*\)\s*\n((?:\s*[-+0-9.eEdD]+(?:\s+[-+0-9.eEdD]+){2}\s*\n){3})", text))
    pos_matches = list(re.finditer(r"ATOMIC_POSITIONS\s*\(\s*crystal\s*\)\s*\n((?:\s*[A-Za-z][A-Za-z0-9]*\s+[-+0-9.eEdD]+\s+[-+0-9.eEdD]+\s+[-+0-9.eEdD]+(?:\s+[01]\s+[01]\s+[01])?\s*\n)+)", text))
    if not cell_matches or not pos_matches:
        return fallback_structure
    mat_rows = [list(map(float, ln.split()[:3])) for ln in cell_matches[-1].group(1).strip().splitlines()[:3]]
    pos_lines = [ln.strip() for ln in pos_matches[-1].group(1).strip().splitlines() if ln.strip()]
    if nat is not None and len(pos_lines) < nat:
        return fallback_structure
    if nat is not None:
        pos_lines = pos_lines[:nat]
    sp_list, coords = [], []
    for ln in pos_lines:
        parts = ln.split()
        sp_list.append(parts[0])
        coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return Structure(Lattice(mat_rows), sp_list, coords, coords_are_cartesian=False)


def _parse_qe_time_str(s):
    """Parse QE timing token like '1m21.97s', '2h 3m 4.1s', or '48.12s' into seconds."""
    if not s:
        return None
    s = s.strip()
    h = re.search(r"(\d+)\s*h", s)
    m = re.search(r"(\d+)\s*m", s)
    sec = re.search(r"([0-9.]+)\s*s", s)
    tot = 0.0
    if h:
        tot += 3600.0 * float(h.group(1))
    if m:
        tot += 60.0 * float(m.group(1))
    if sec:
        tot += float(sec.group(1))
    return round(tot, 3) if (h or m or sec) else None


def parse_convergence_metrics(text):
    """Extract SCF step counts, BFGS step count, final force/pressure, and PWSCF timing."""
    scf_iters = [int(x) for x in re.findall(r"convergence has been achieved in\s+(\d+)\s+iterations", text)]
    m_bfgs = re.search(r"bfgs converged in\s+(\d+)\s+scf cycles and\s+(\d+)\s+bfgs steps", text)
    forces = [float(x) for x in re.findall(r"Total force\s*=\s*([0-9.Ee+-]+)", text)]
    press = [float(x) for x in re.findall(r"P=\s*([-0-9.Ee+]+)", text)]
    m_time = re.findall(r"PWSCF\s*:\s*(.+?)\s*CPU\s*(.+?)\s*WALL", text)
    cpu_s = _parse_qe_time_str(m_time[-1][0]) if m_time else None
    wall_s = _parse_qe_time_str(m_time[-1][1]) if m_time else None
    return {
        "job_done": "JOB DONE." in text,
        "scf_converged_blocks": len(scf_iters),
        "total_scf_iterations": int(sum(scf_iters)),
        "bfgs_scf_cycles": int(m_bfgs.group(1)) if m_bfgs else len(scf_iters),
        "bfgs_steps": int(m_bfgs.group(2)) if m_bfgs else max(0, len(scf_iters) - 1),
        "final_total_force_ry_bohr": forces[-1] if forces else None,
        "final_pressure_kbar": press[-1] if press else None,
        "pwscf_cpu_seconds": cpu_s,
        "pwscf_wall_seconds": wall_s,
    }


def relax_detailed(
    structure,
    name,
    workdir,
    nproc=8,
    magnetic=False,
    timeout=7200,
    tight=False,
    max_retries=1,
    clean_scratch=True,
):
    """Run vc-relax with deterministic retry rules and return a metadata dictionary (cached by name)."""
    workdir = Path(workdir)
    run = workdir / name
    run.mkdir(parents=True, exist_ok=True)
    done = run / "energy_per_atom.txt"
    meta_path = run / "run_meta.json"
    rel_path = run / "relaxed_structure.json"
    if done.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        meta["energy_per_atom_ev"] = float(done.read_text())
        meta["from_cache"] = True
        return meta
    if done.exists():
        e_cached = float(done.read_text())
        return {
            "name": name,
            "energy_per_atom_ev": e_cached,
            "converged": True,
            "from_cache": True,
            "wall_seconds": 0.0,
            "core_hours": 0.0,
            "nproc": int(nproc),
            "tight": bool(tight),
        }

    if not (run / "pseudo").exists():
        os.symlink(PSEUDO_DIR, run / "pseudo")

    species = sorted({str(s.specie) for s in structure})
    pseudo_hashes = {sp: {"file": pseudo_file(sp), "sha256": pseudo_sha256(sp)} for sp in species}
    nk = nk_pools(nproc)
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "1")

    attempts_spec = [
        {"attempt": 1, "mixing_beta": 0.4, "electron_maxstep": 200, "mixing_mode": None, "nstep": 80 if tight else 60},
        {"attempt": 2, "mixing_beta": 0.2, "electron_maxstep": 300, "mixing_mode": "local-TF", "nstep": 120 if tight else 100},
    ][: 1 + max(0, int(max_retries))]

    cur_struct = structure
    total_wall = 0.0
    last_err = None
    attempt_logs = []

    for spec in attempts_spec:
        att = spec["attempt"]
        pwin = pw_input(
            cur_struct,
            "x",
            magnetic=magnetic,
            tight=tight,
            nstep=spec["nstep"],
            mixing_beta=spec["mixing_beta"],
            electron_maxstep=spec["electron_maxstep"],
            mixing_mode=spec["mixing_mode"],
        )
        in_file = "pw.in" if att == 1 else f"pw_attempt{att}.in"
        out_file = "pw.out" if att == 1 else f"pw_attempt{att}.out"
        (run / in_file).write_text(pwin)
        if att > 1:
            (run / "pw.in").write_text(pwin)

        # Launcher fault guard (retry transient MPI startup crash without counting as physical failure)
        text = ""
        dt_att = 0.0
        for launch_try in range(3):
            t0 = time.perf_counter()
            try:
                with open(run / out_file, "w") as out:
                    subprocess.run(
                        [
                            str(QE_BIN / "mpirun"),
                            "--bind-to",
                            "none",
                            "-np",
                            str(nproc),
                            str(QE_BIN / "pw.x"),
                            "-nk",
                            str(nk),
                            "-in",
                            in_file,
                        ],
                        cwd=run,
                        stdout=out,
                        stderr=subprocess.STDOUT,
                        timeout=timeout,
                        check=False,
                        env=env,
                    )
                dt_att += time.perf_counter() - t0
                text = (run / out_file).read_text(errors="replace")
            except subprocess.TimeoutExpired:
                dt_att += time.perf_counter() - t0
                text = (run / out_file).read_text(errors="replace") if (run / out_file).exists() else ""
                last_err = f"QE timeout after {timeout}s on attempt {att}"
                break
            if "Program PWSCF" in text:
                break
            time.sleep(1.0 + launch_try)

        total_wall += dt_att
        if att > 1 and (run / out_file).exists():
            shutil.copyfile(run / out_file, run / "pw.out")

        try:
            e_tot = parse_final_energy(text, require_converged=True)
            e_pa = float(e_tot / len(structure))
            rel_s = parse_relaxed_structure(text, fallback_structure=cur_struct)
            conv = parse_convergence_metrics(text)
            if clean_scratch and (run / "tmp").exists():
                shutil.rmtree(run / "tmp", ignore_errors=True)
            done.write_text(f"{e_pa:.8f}")
            rel_path.write_text(json.dumps(rel_s.as_dict()))
            meta = {
                "name": name,
                "energy_per_atom_ev": e_pa,
                "converged": True,
                "from_cache": False,
                "attempt_succeeded": att,
                "attempts_run": att,
                "wall_seconds": round(total_wall, 3),
                "core_hours": round(total_wall * int(nproc) / 3600.0, 6),
                "nproc": int(nproc),
                "nk": int(nk),
                "tight": bool(tight),
                "ecutwfc_ry": 60 if tight else 40,
                "ecutrho_ry": 300 if tight else 200,
                "kgrid": kgrid(cur_struct, 0.2 if tight else 0.3),
                "pseudopotentials": pseudo_hashes,
                "convergence": conv,
                "attempt_logs": attempt_logs,
            }
            meta_path.write_text(json.dumps(meta, indent=2))
            return meta
        except Exception as exc:
            last_err = str(exc)
            attempt_logs.append({"attempt": att, "wall_seconds": round(dt_att, 3), "error": last_err})
            inter_s = parse_relaxed_structure(text, fallback_structure=None)
            if inter_s is not None and len(inter_s) == len(structure):
                cur_struct = inter_s

    if clean_scratch and (run / "tmp").exists():
        shutil.rmtree(run / "tmp", ignore_errors=True)
    fail_meta = {
        "name": name,
        "energy_per_atom_ev": None,
        "converged": False,
        "from_cache": False,
        "attempts_run": len(attempts_spec),
        "wall_seconds": round(total_wall, 3),
        "core_hours": round(total_wall * int(nproc) / 3600.0, 6),
        "nproc": int(nproc),
        "nk": int(nk),
        "tight": bool(tight),
        "pseudopotentials": pseudo_hashes,
        "error": last_err,
        "attempt_logs": attempt_logs,
    }
    (run / "failed_meta.json").write_text(json.dumps(fail_meta, indent=2))
    raise RuntimeError(last_err or "QE relaxation failed after retries")


def relax(structure, name, workdir, nproc=12, magnetic=False, timeout=7200, tight=False):
    """Run a vc-relax and return energy per atom in eV. Cached by name."""
    workdir = Path(workdir)
    run = workdir / name
    run.mkdir(parents=True, exist_ok=True)
    done = run / "energy_per_atom.txt"
    if done.exists():
        return float(done.read_text())
    if not (run / "pseudo").exists():
        os.symlink(PSEUDO_DIR, run / "pseudo")
    (run / "pw.in").write_text(pw_input(structure, "x", magnetic=magnetic, tight=tight))
    nk = nk_pools(nproc)
    with open(run / "pw.out", "w") as out:
        subprocess.run([str(QE_BIN / "mpirun"), "--bind-to", "none", "-np", str(nproc), str(QE_BIN / "pw.x"), "-nk", str(nk), "-in", "pw.in"],
                       cwd=run, stdout=out, stderr=subprocess.STDOUT, timeout=timeout, check=False)
    text = (run / "pw.out").read_text()
    e = parse_final_energy(text) / len(structure)
    done.write_text(f"{e:.8f}")
    return e
