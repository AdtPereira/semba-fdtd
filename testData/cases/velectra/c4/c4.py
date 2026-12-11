# %% Velectra cross-talk experiment, case D (c4): the TWO thin wires inside the closed PEC cylinder WITH THE CENTRAL CAP.
#
# Purpose: case D = case C (c3) with ONE change: the central cap of the real prototype, a PEC plate across the cylinder at mid-length
# (z = 1000 mm, k = 200) with a hole round each wire (16 mm in the prototype). Wires, terminals, generator, probes, .exc file, grid, time
# step and window are those of case C. The cap is modelled as a zero-thickness PEC plane (the 4 mm of the real plate are below one 5 mm
# cell); the 16 mm hole is 12 faces on the 5 mm grid (19.5 mm equivalent diameter); the 64 blind screw pockets are not modelled.
# Three curves are compared: semba-fdtd with the terminals exactly as they are in the JSON, the analytic MTL of the wire pair inside the
# cylinder with the PHYSICAL radius (no fitted r_eff; it knows nothing about the cap), and the case C FDTD result. The main result is the
# change C -> D: the analytic change is zero, so the whole change of the FDTD results is the effect of the cap (the thin-wire offset of the
# model cancels in it). The figure c4_vs_c3.png shows exactly that.
#
# This file only orchestrates; each step lives in its own module (same folder):
#   c4_common.py         constants, PASS/WARN/FAIL log, file search, repository paths, C -> D limits
#   c4_input.py          static check of c4.fdtd.json + the .exc file; the cylinder wall (ring at k = 100, closed); the central cap (k = 200,
#                        disc with one hole per wire); roles of wires and probes from positions; analytic inductance matrices
#   c4_solver.py         run plan (MPI by default, steps/time as semba-fdtd computes them), run with live progress bar and
#                        ETA (follows <case>_Report.txt), clean stop on interrupt, loading of the four probe currents
#   c4_calibration.py    aggressor on the first pass: peaks, delay, Zc seen by the source, effective L' and C', charge
#   c4_crosstalk.py      NE/FE voltages, peaks, polarity, transfer function, late-time ring-down (50 ohm case)
#   c4_analytic.py       MTL reference (circular image method, exact in frequency) and its difference to semba-fdtd
#   c4_cd.py             C -> D comparison against the c3 results of the same case (peak change, Zc, transfer function)
#   c4_solver_report.py  Energy.dat / Report.txt / Warnings.txt checks, absorbing borders listed in the Report
#   c4_plots.py          three figures: c4_time.png (I, V), c4_db.png (transfer function, ring-down), c4_vs_c3.png (cap effect, D against C)
#   c4_json_tools.py     not imported here: `check` compares an exported c4.fdtd.json with c3.fdtd.json, `make` builds a reference
#
# One copy of the code, one subfolder per case (each holds its c4.fdtd.json, the .exc file and the results of its runs):
#   50ohm/    the real experiment: 50 ohm on the four ends, 300 ns window (38944 steps); compared with c3/50ohm
#   matched/  349.1 ohm (Zc of one wire inside the cylinder, physical radius) on the four ends, ~40 ns window (5192 steps): no ring-down;
#             compared with c3/matched
# Boundaries are always PML. Choose the case with C4_CASE (subfolder name or a path; default 50ohm): C4_CASE=matched python c4.py
# Usage (from anywhere, or cell by cell in VS Code):
#   python c4.py            check the input, run semba-fdtd (live progress bar), analyse the result
#   python c4.py --no-run   check the input and analyse the results of a run already made
# In the interactive window (VS Code / Jupyter): set os.environ["C4_NO_RUN"] = "1" before cell 1, or simply do not run
# cell 2; `solver` stays None and the probes are read from the .dat files of the case folder.
# Needs for the C -> D cell: the c3 results of the same case, in ../c3/<case>/ (c3_results.npz for 50ohm, c3_results_matched.npz for
# matched; run c3.py first) or the file named by C3_RESULTS. Without them the comparison is skipped (WARN) and c4_vs_c3.png is not drawn.
# Environment: SEMBA_EXE (path of semba-fdtd), REPO_ROOT (default: nearest parent folder with src_pyWrapper),
# C4_NO_RUN=1 (same as --no-run), C4_MCELLS_PER_S (speed for the a-priori time estimate; else the last Report.txt).
# MPI is the DEFAULT: C4_MPI_RANKS=8 (1 = serial run with the serial build), C4_MPI_DIR=x (never z with wires), MPIRUN
# (default /usr/local/bin/mpirun if it exists), C4_MPI_FLAGS; SEMBA_EXE defaults to <repo>/build-mpi/bin/semba-fdtd when
# ranks > 1. See mpi_settings in c4_solver.py. On a machine without the MPI build (e.g. the laptop) set C4_MPI_RANKS=1.
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(HERE))                         # the c4_*.py modules

from c4_analytic import compare_transfer, compare_with_mtl
from c4_cd import compare_with_c3, load_c3
from c4_calibration import calibrate
from c4_common import Log, repo_paths
from c4_crosstalk import crosstalk, late_time, transfer_function
from c4_input import load_case
from c4_plots import plot_compare, plot_db, plot_time
from c4_solver import load_currents, run_solver
from c4_solver_report import border_check, energy_check, report_check, warnings_check

NO_RUN = "--no-run" in sys.argv or os.environ.get("C4_NO_RUN") == "1"
solver = None        # stays None when cell 2 is skipped or --no-run: the probes are then read from the .dat files
CASE = "c4.fdtd.json"
CASE_NAME = os.environ.get("C4_CASE", "50ohm")        # subfolder of the code folder, or a path; set it before cell 1
CASE_DIR = Path(CASE_NAME) if Path(CASE_NAME).is_absolute() else HERE / CASE_NAME
if not (CASE_DIR / CASE).exists():
    found = sorted(p.parent.name for p in HERE.glob("*/" + CASE))
    raise SystemExit(f"{CASE_DIR / CASE} not found. Case folders next to the code: {found}. Set C4_CASE to one of them.")
# MPI by default (ewing scalability tests, 2026-11-17: 8 ranks cutting in x was the fastest; -mpidir z fails with wires).
# Every value can be overridden from the environment before cell 1; C4_MPI_RANKS=1 gives the serial run and the serial build.
os.environ.setdefault("C4_MPI_RANKS", "8")
os.environ.setdefault("C4_MPI_DIR", "x")
if os.path.exists("/usr/local/bin/mpirun"):           # the mpirun of ewing, built with Slurm support
    os.environ.setdefault("MPIRUN", "/usr/local/bin/mpirun")
REPO, SEMBA_EXE, SPINIT_FOLDER = repo_paths(HERE)
if "SEMBA_EXE" not in os.environ and os.environ["C4_MPI_RANKS"] != "1":
    SEMBA_EXE = str(REPO / "build-mpi" / "bin" / "semba-fdtd")     # MPI build, next to build/ in the repository
log = Log()

# %% 1. Static check of the input file (no solver needed)
case = load_case(CASE_DIR, CASE, log)

# %% 2. Run semba-fdtd, unless --no-run. Prints the run plan, then a progress bar updated in place (50ohm: about 13 min
# with 8 MPI ranks, 13.5 Mcells with the PML; matched: about 3 min). Interrupt = clean stop; the solver reports every ~60 s.
solver = None if NO_RUN else run_solver(case, REPO, SEMBA_EXE, SPINIT_FOLDER)

# %% 3. Probe currents (positive along the polyline, near end -> far end): aggressor and victim, near and far
t, I = load_currents(case, solver)

# %% 4. Aggressor on the first pass of the pulse: peaks, delay, Zc seen by the source, effective L' and C', charge
cal = calibrate(case, t, I, log)

# %% 5. Victim: NE and FE voltages, peaks and polarity
xt = crosstalk(case, t, I, log)

# %% 6. Transfer function in the band of the source, and the ring-down of the mismatched line (50 ohm case)
tf = transfer_function(case, t, xt)
late_time(case, t, I, xt, log)

# %% 7. Analytic reference (physical radius): MTL of the wire pair in the cylinder, time and frequency domain
curves = compare_with_mtl(case, cal, xt, t, I, log)
compare_transfer(case, tf, log)

# %% 7b. C -> D: the change against case C (same case name, c3 results): the effect of the central cap (the analytic change is zero)
cd = compare_with_c3(case, cal, xt, tf, t, I, load_c3(HERE, case, log), log)

# %% 8. Optional: energy decay and solver messages
energy_check(case.HERE, log, min_db=50.0 if not case.matched else 30.0)   # matched: ~40 ns, only a few reports
border_check(case.HERE, case.bnd_xy, log)
warnings_check(case.HERE, log)
report_check(case.HERE, case.dt_solver, log)

# %% 9. Summary
log.summary(f"case D (c4), {case.name}")

# %% 10. Save the results of case D (the case folder: c4_results.npz for 50ohm, c4_results_matched.npz for matched)
out_npz = "c4_results_matched.npz" if case.matched else "c4_results.npz"
np.savez(case.WORK / out_npz, t=t, V_NE=xt.V["NE"], V_FE=xt.V["FE"], **{f"I_{k}": v for k, v in I.items()})

# %% 11. Plots
plot_time(case, cal, xt, curves, t, I, case.WORK / "c4_time.png", cd)   # currents and voltages, with case C
plot_db(case, tf, curves, t, I, case.WORK / "c4_db.png", cd)            # transfer function and ring-down, in dB, with case C
plot_compare(case, xt, tf, t, I, cd, case.WORK / "c4_vs_c3.png")        # the effect of the central cap: D - C in time and frequency

# %%
