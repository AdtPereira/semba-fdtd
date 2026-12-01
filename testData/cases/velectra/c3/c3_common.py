"""Shared pieces of the c3 (case C) pre/post-processing: constants, PASS/WARN/FAIL log, file search, repo paths.

Case C = case B (c2) with the ground plane replaced by the closed PEC cylinder (R = 400 mm, L = 2 m)."""
import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

C0 = 299792458.0
ETA0 = 376.730313668
MU0 = 4e-7 * math.pi
CFLN = 0.8                 # HEURCFL of semba-fdtd (fdetypes.F90): dt is corrected to CFLN * dt_CFL
trapz = getattr(np, "trapezoid", None) or np.trapz

ROLES = ("agg_near", "agg_far", "vic_near", "vic_far")      # the four probed wire ends
# What every case folder shares; height, grid, terminals and window come from each JSON (deviations are reported, not fatal).
# Geometry of case C (revision of 2026-11-25): the wires of case B (same indices: i = 74 and 94, j = 24, so s = 100 mm, L = 2 m, r = 0.5 mm,
# dx = 5 mm) with h = 100 mm counted from the bottom of the cylinder (j = 4, y = -400 mm = the plane of case B), in a grid of 168 x 168 x 400
# cells (origin -0.42, -0.42, 0) that holds the closed PEC cylinder of radius 400 mm; PML on x and y (physically irrelevant behind the
# closed shell, kept for the convention of c1 and c2). At x = +-50 mm the true circle is at y = -396.9 mm (j = 4.6), so the staircase puts the
# wall at j = 5 under both wires: h_mesh = 95 mm (1.9 mm closer than the circle). The analytic reference uses the true circle; the
# difference is a staircase effect of the mesh, not physics.
EXPECTED = dict(height=0.100, height_mesh=0.095, length=2.0, radius=0.5e-3, dx=5e-3, cells=[168, 168, 400], sep=0.100,
                origin=[-0.42, -0.42, 0.0], cyl_R=0.400, wall_j=4, wall_j_wires=5,
                idx_agg=([74, 24, 0], [74, 24, 400]), idx_vic=([94, 24, 0], [94, 24, 400]))
WINDOW_MISMATCHED = 300e-9 # window of the 50 ohm case (tutorial): the mismatch (Zc ~ 300 ohm against 50 ohm) rings for ~150 ns
BAND = (3e6, 100e6)        # usable FDTD band for the transfer function comparison (tutorial, section 1.3)
SRC_FLOOR_DB = -40.0       # use the transfer function only where the source spectrum is above this
NULL_HALF_WIDTH = 4e6      # bins this close to a line resonance n*c/(2L) are skipped in the dB comparison
LATE_START = 175e-9        # 50 ohm case: the echo of the mismatched line was below -40 dB after about 150 to 160 ns (Mur run)
MATCH_TOL = 0.02           # terminals within 2 % of the analytic Zc of the physical radius count as matched
H_PLANE = 0.100            # height of the wires over the plane of case B (the plane the cylinder replaces)
# B -> C: the change of the FDTD peaks and of |H| against the change of the analytic line (the offset of the thin-wire model, the
# same in B and C, cancels in this difference). 'A few percent' of the tutorial (5.2) is taken as a WARN limit, not a fail.
BC_WARN_PCT = 3.0          # WARN: B -> C change of a peak differs from the analytic change by more than this many points
BC_FAIL_PCT = 10.0         # FAIL: ... by more than this many points (a leak in the shell, a wrong wall height)
BC_WARN_DB = 1.5           # WARN: B -> C change of |H| differs from the analytic change by more than this (dB)
BC_FAIL_DB = 6.0           # FAIL: ... by more than this (dB)
B_RESULTS = {False: "c2_results.npz", True: "c2_results_matched.npz"}    # case B numbers (50ohm / matched), key = matched


def zc_wire_plane(h, r):
    """Characteristic impedance of one round wire of radius r at height h over a PEC plane (exact image formula)."""
    return ETA0 / (2 * math.pi) * math.acosh(h / r)


def solver_time_plan(dt_json, n_json, dx, dy=None, dz=None):
    """How semba-fdtd turns timeStep / numberOfSteps of the JSON into the run it really does.
    Mirrors OpenSEMBA/fdtd (checked on commit cd069a6):
      semba_fdtd.F90 ~l.625-660: dt_CFL = 1 / (c sqrt(1/dx^2 + 1/dy^2 + 1/dz^2)); if dt_json == 0 or
                                 dt_json > HEURCFL * dt_CFL, dt becomes HEURCFL * dt_CFL (HEURCFL = 0.8)
      semba_fdtd.F90 ~l.385-411: the final step is then int(dt_json / dt * N_json) (truncated), so the simulated
                                 time N * dt is kept to within one step. Not applied when dt_json == 0.
    The switches -cfl and -n (additionalArguments, or flags of the FDTD object) change this; the monitor of
    c3_solver reads the real numbers from _Report.txt anyway."""
    dy, dz = dy or dx, dz or dx
    dt_cfl = 1.0 / (C0 * math.sqrt(1 / dx ** 2 + 1 / dy ** 2 + 1 / dz ** 2))
    dt_limit = CFLN * dt_cfl
    corrected = dt_json == 0 or dt_json > dt_limit
    dt = dt_limit if corrected else dt_json
    n_final = int(dt_json / dt * n_json) if (corrected and dt_json != 0) else n_json
    return SimpleNamespace(dt_json=dt_json, n_json=n_json, t_json=dt_json * n_json, dt_cfl=dt_cfl, dt_limit=dt_limit,
                           corrected=corrected, dt=dt, n_final=n_final, t_final=n_final * dt)


class Log:
    """Collects the PASS / WARN / FAIL / INFO lines and prints the final summary."""

    def __init__(self):
        self.rows = []                                 # (level, name, detail)

    def check(self, ok, name, detail="", level="FAIL"):
        self.rows.append(("PASS" if ok else level, name, detail))
        return ok

    def info(self, name, detail=""):
        self.rows.append(("INFO", name, detail))

    def summary(self, title="case C (c3)"):
        print(f"\n=========== {title} summary ===========")
        for lvl, name, detail in self.rows:
            print(f"[{lvl:4s}] {name}" + (f": {detail}" if detail else ""))
        n = {k: sum(1 for r in self.rows if r[0] == k) for k in ("PASS", "WARN", "FAIL")}
        if sum(n.values()) == 0:                       # an empty log must never read as a success
            print("\n0 checks ran -> NOTHING WAS VALIDATED. Call load_case with this same Log object "
                  "(log = Log() once, before load_case, and do not create it again).")
            return 1
        print(f"\n{n['PASS']} passed, {n['WARN']} warnings, {n['FAIL']} failed"
              + ("  -> case C checked (read the INFO lines: the differences to the analytic line and to case B are the result)" if n["FAIL"] == 0 else "  -> fix the failed items (wall, grid, B -> C change) before trusting case C"))
        return n["FAIL"]


def find_file(root, name_or_glob):
    """First match in root, then recursively (Elemwave writes the results to ugrfdtd/)."""
    root = Path(root)
    hits = sorted(root.glob(name_or_glob)) or sorted(root.rglob(name_or_glob))
    return hits[0] if hits else None


def find_repo(start):
    """Walk up from the case folder until a folder holding src_pyWrapper is found (any depth)."""
    start = Path(start)
    for p in [start, *start.parents]:
        if (p / "src_pyWrapper").is_dir():
            return p
    return start.parents[2] if len(start.parents) > 2 else start


def repo_paths(here):
    """(REPO, SEMBA_EXE, SPINIT_FOLDER); REPO_ROOT and SEMBA_EXE environment variables override the defaults."""
    repo = Path(os.environ["REPO_ROOT"]) if "REPO_ROOT" in os.environ else find_repo(here)
    exe = os.environ.get("SEMBA_EXE", str(repo / "build" / "bin" / "semba-fdtd"))
    return repo, exe, repo / "testData" / "spinit"
