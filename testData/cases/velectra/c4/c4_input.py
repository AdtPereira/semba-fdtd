"""Static check of the c4.fdtd.json + .exc input (no solver needed). Returns everything the later steps use.

Case D = case C (c3: the two wires inside the closed PEC cylinder, R = 400 mm, axis z through the grid origin, grid
168 x 168 x 400) plus the central cap: a PEC plane at k = 200 (z = 1000 mm) with a hole round each wire. The role of every wire and probe is found from positions, not from names: the
aggressor is the cable that starts at the generator node, a probe belongs to the wire whose (i, j) it sits on, and it
is near/far by its k.

The cylinder wall is read from the PEC 'cell' intervals of the JSON, cut at a quarter of the line (k = 100, away from the cap at k = 200): that
cross-section must be a closed ring of radius about 400 mm centred on the origin, with its wall at j = 4 (y = -400 mm)
under both wires. The cap is read from the PEC intervals that lie in the plane k = 200 (_cap). If Elemwave writes the cylinder in another form (conformal mesher, triangles), the check says so (WARN)
and prints what the PEC elements contain; the analytic reference does not depend on it.
"""
import json
import math
import os
from types import SimpleNamespace

import numpy as np

from c4_analytic import lmat
from c4_common import C0, EXPECTED, MATCH_TOL, ROLES, WINDOW_MISMATCHED, find_file, solver_time_plan


def load_case(here, case_name, log):
    case_path = find_file(here, case_name)
    assert case_path is not None, f"{case_name} not found in {here}"
    work = case_path.parent
    os.chdir(work)                                   # semba-fdtd runs and writes its outputs here
    inp = json.loads(case_path.read_text())
    c = SimpleNamespace(case_path=case_path, WORK=work, inp=inp, HERE=here, name=work.name)
    log.info("case folder", str(work))
    _geometry(c, log)
    _wall(c, log)
    _cap(c, log)
    _boundaries_and_probes(c, log)
    _excitation(c, log)
    _time_and_references(c, log)
    return c


def _geometry(c, log):
    inp = c.inp
    mats = {m["id"]: m for m in inp["materials"]}
    elements = {e["id"]: e for e in inp["mesh"]["elements"]}
    coords = {k["id"]: k["relativePosition"] for k in inp["mesh"]["coordinates"]}
    c.mats, c.elements, c.coords = mats, elements, coords
    grid = inp["mesh"]["grid"]
    dx, origin, ncell = grid["steps"]["x"][0], grid["origin"], grid["numberOfCells"]
    c.dx, c.origin, c.ncell = dx, origin, ncell
    log.check(grid["steps"]["y"][0] == dx and grid["steps"]["z"][0] == dx, "cubic cells", f"dx = {dx * 1e3:g} mm")
    log.check(abs(dx - EXPECTED["dx"]) < 1e-12 and list(ncell) == EXPECTED["cells"], "grid is 168 x 168 x 400 cells of 5 mm (c4_common.EXPECTED)",
              f"dx = {dx * 1e3:g} mm, cells = {ncell} (case B was 168 x 88 x 400, case C the same grid as D)")
    log.check(all(abs(a - b) < 1e-12 for a, b in zip(origin, EXPECTED["origin"])), "grid origin (-0.42, -0.42, 0)", f"{origin}")

    # wires: aggressor = the cable that starts at the generator node
    gen = inp["sources"][0]
    c.gen = gen
    c.gen_pos = coords[elements[gen["elementIds"][0]]["coordinateIds"][0]]
    cables = [a for a in inp["materialAssociations"] if a.get("type") == "cable"]
    log.check(len(cables) == 2, "two cables (aggressor and victim)", f"{len(cables)} found")
    W = {}
    for cab in cables:
        i0, i1 = elements[cab["elementIds"][0]]["coordinateIds"]
        p0, p1 = coords[i0], coords[i1]
        w = SimpleNamespace(name=cab["name"], p0=p0, p1=p1, mat=mats[cab["materialId"]],
                            term_n=mats[cab["initialTerminalId"]], term_f=mats[cab["endTerminalId"]])
        W["agg" if p0 == c.gen_pos else "vic"] = w
    log.check(set(W) == {"agg", "vic"}, "one wire starts at the generator node (aggressor), the other is the victim",
              f"{ {k: (w.name, w.p0) for k, w in W.items()} }")
    agg, vic = W["agg"], W["vic"]
    c.W = W
    for k, w in W.items():
        log.check(w.p0[0] == w.p1[0] and w.p0[1] == w.p1[1] and w.p1[2] > w.p0[2],
                  f"{k}: wire parallel to z, near end at the lower k", f"{w.p0} -> {w.p1}")
    log.check(agg.p0[2] == vic.p0[2] and agg.p1[2] == vic.p1[2] and agg.p0[1] == vic.p0[1],
              "both wires have the same ends in z and the same height j")
    log.check([list(agg.p0), list(agg.p1)] == [list(v) for v in EXPECTED["idx_agg"]]
              and [list(vic.p0), list(vic.p1)] == [list(v) for v in EXPECTED["idx_vic"]],
              "wire indices as in c3: aggressor [74,24,0]->[74,24,400], victim [94,24,0]->[94,24,400]",
              f"aggressor {agg.p0}->{agg.p1}, victim {vic.p0}->{vic.p1}")
    c.length = (agg.p1[2] - agg.p0[2]) * dx
    c.sep = abs(vic.p0[0] - agg.p0[0]) * dx
    c.radius = agg.mat["radius"]
    log.check(vic.mat["radius"] == c.radius, "same wire radius", f"r = {c.radius * 1e3:g} mm")
    log.check(c.radius / dx <= 0.11, "wire radius / dx below the thin-wire stability limit 0.11",
              f"r/dx = {c.radius / dx:.3f}")
    log.info("grid", f"{ncell[0]} x {ncell[1]} x {ncell[2]} cells = {ncell[0] * ncell[1] * ncell[2] / 1e6:.2f} Mcells "
                     f"(before the PML layers)")

    # terminals: pure resistors, one value for the four ends (50 ohm in the real experiment, Zc of the wire when matched)
    def res(term):
        t_ = term["terminations"][0]
        return t_["resistance"], t_["type"] == "series" and t_.get("capacitance", 0) >= 1e20
    for name, term in {"agg near (R_S)": agg.term_n, "agg far (R_L)": agg.term_f, "vic near (NE)": vic.term_n,
                       "vic far (FE)": vic.term_f}.items():
        log.check(res(term)[1], f"{name} terminal {term['name']} is a pure resistor", f"{term['terminations'][0]}")
    c.R = (res(agg.term_n)[0], res(agg.term_f)[0], res(vic.term_n)[0], res(vic.term_f)[0])   # R_S, R_L, R_NE, R_FE
    log.check(len(set(c.R)) == 1, "the four ends have the same resistance", f"R_S, R_L, R_NE, R_FE = {c.R}", "WARN")
    used = {w.term_n["id"] for w in W.values()} | {w.term_f["id"] for w in W.values()}
    spare = [m["name"] for m in inp["materials"] if m["type"] == "terminal" and m["id"] not in used]
    log.check(not spare, "no terminal material is left unused in the JSON (old 296/313 ohm leftovers)", f"unused: {spare}", "WARN")

    c.x = (origin[0] + agg.p0[0] * dx, origin[0] + vic.p0[0] * dx)         # wire x positions (m)
    c.yw = origin[1] + agg.p0[1] * dx                                        # wire y position (m), same for both


def _pec_cross_section(c):
    """Boolean map G[i, j] of the PEC nodes of the 'cell' intervals that cross the plane k = nz // 4 (a quarter of the line: the wall
    only; the central cap is at k = nz // 2 and is read by _cap), and a description of every PEC element."""
    nx, ny, nz = c.ncell
    kmid = nz // 4
    G = np.zeros((nx + 1, ny + 1), bool)
    pec_ids = [e for a in c.inp["materialAssociations"] if c.mats[a["materialId"]]["type"] == "pec"
               for e in a["elementIds"]]
    desc = []
    for eid in pec_ids:
        el = c.elements[eid]
        ivs = el.get("intervals", [])
        desc.append(f"element {eid} '{el.get('name')}' type {el.get('type')}: {len(ivs)} intervals, "
                    f"keys {sorted(el)}")
        for (a0, a1, a2), (b0, b1, b2) in ivs:
            if min(a2, b2) <= kmid <= max(a2, b2):
                G[max(0, min(a0, b0)):min(nx, max(a0, b0)) + 1, max(0, min(a1, b1)):min(ny, max(a1, b1)) + 1] = True
    return G, desc


def _sealed(G, probes):
    """True if none of the 'probes' nodes can be reached from the grid corner through non-PEC nodes (4-connected):
    the wall is closed, nothing leaks from the wire region to the Mur faces."""
    nx, ny = G.shape
    free = ~G
    start = next(((i, j) for i, j in ((0, 0), (nx - 1, 0), (0, ny - 1), (nx - 1, ny - 1)) if free[i, j]), None)
    if start is None:
        return True
    seen = np.zeros_like(G)
    seen[start] = True
    stack = [start]
    while stack:
        i, j = stack.pop()
        for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
            if 0 <= a < nx and 0 <= b < ny and free[a, b] and not seen[a, b]:
                seen[a, b] = True
                stack.append((a, b))
    return not any(seen[p] for p in probes)


def _wall(c, log):
    """The closed PEC cylinder, from the PEC intervals cut at the middle of the line."""
    dx, o, W = c.dx, c.origin, c.W
    jw, iw = W["agg"].p0[1], (W["agg"].p0[0], W["vic"].p0[0])
    G, desc = _pec_cross_section(c)
    c.wall = None
    if G.sum() < 100:                                # not a cylinder in cell intervals
        log.check(False, "cylinder wall found in the PEC cell intervals of the JSON (cut at k = 100)",
                  f"only {int(G.sum())} PEC nodes there. PEC elements: {' | '.join(desc) or 'none'}. "
                  f"Open c4.fdtd.json and check that the wall sits at y = -400 (j = 4 at x = 0, j = 5 at x = +-50) and that the shell "
                  f"is closed; the analytic reference below does not depend on this check", "WARN")
        c.h = (jw - EXPECTED["wall_j"]) * dx           # not read from the file: assume the intended wall at j = 4
        return
    ii, jj = np.nonzero(G)
    x, y = o[0] + ii * dx, o[1] + jj * dx
    r = np.hypot(x, y)
    cx, cy = 0.5 * (x.max() + x.min()), 0.5 * (y.max() + y.min())
    R = EXPECTED["cyl_R"]
    log.check(abs(r.mean() - R) <= dx and abs(cx) <= dx and abs(cy) <= dx,
              "PEC cross-section is a ring of radius about 400 mm centred on the axis (k = 100)",
              f"{int(G.sum())} PEC nodes, radius mean {r.mean() * 1e3:.1f} mm (min {r.min() * 1e3:.1f}, max "
              f"{r.max() * 1e3:.1f}), extent centre ({cx * 1e3:+.1f}, {cy * 1e3:+.1f}) mm")
    below = {}
    for name, i in zip(("aggressor", "victim"), iw):
        js = np.nonzero(G[i, :])[0]
        js = js[js < jw]
        below[name] = int(js.max()) if len(js) else None
    ok = all(v == EXPECTED["wall_j_wires"] for v in below.values())
    c.h = (jw - below["aggressor"]) * dx if below["aggressor"] is not None else float("nan")
    log.check(ok, "meshed wall under both wires at j = 5 (y = -395 mm; the true circle is at -396.9 mm), so h_mesh = 95 mm",
              f"wall j under aggressor {below['aggressor']}, under victim {below['victim']}; wire j = {jw}; "
              f"h = {c.h * 1e3:.0f} mm (another j shifts the result by the staircase, "
              f"not by physics; use the conformal mesher if offered)")
    sealed = _sealed(G, [(i, jw) for i in iw])
    log.check(sealed, "wall is closed: the wire region cannot reach the open x/y faces through free nodes (no leak in the shell)",
              "closed ring" if sealed else "LEAK: free nodes connect the wires to the outside at k = 100")
    c.wall = SimpleNamespace(G=G, radius_mean=float(r.mean()), j_under=below)


def _cap_faces(c, k):
    """Set of faces (i, j) of the PEC plane k: the 'cell' intervals whose two corners are both at k (a degenerate interval
    [[i1, j1, k], [i0, j0, k]] covers the faces i0..i1-1, j0..j1-1, as in the end discs of the cylinder)."""
    F = set()
    pec_ids = [e for a in c.inp["materialAssociations"] if "type" not in a and c.mats[a["materialId"]]["type"] == "pec"
               for e in a["elementIds"]]
    for eid in pec_ids:
        for (a0, a1, a2), (b0, b1, b2) in c.elements[eid].get("intervals", []):
            if a2 == k and b2 == k:
                F.update((i, j) for i in range(min(a0, b0), max(a0, b0)) for j in range(min(a1, b1), max(a1, b1)))
    return F


def _cap(c, log):
    """The central cap: PEC faces in the plane k = 200, a disc of radius 400 mm with a hole round each wire."""
    dx, o, W = c.dx, c.origin, c.W
    k, R = EXPECTED["cap_k"], EXPECTED["cap_R"]
    F = _cap_faces(c, k)
    c.cap = None
    if not log.check(len(F) > 0, f"central cap: PEC faces in the plane k = {k} (z = {k * dx * 1e3:g} mm)",
                     f"{len(F)} faces" if F else "NONE: the JSON has no PEC surface at mid-length, so this is case C (c3), not D. "
                     "In FreeCAD: Mesh body on CentralCap and link it to the PEC material, then Write SEMBA file"):
        return
    xc = lambda i: o[0] + (i + 0.5) * dx
    yc = lambda j: o[1] + (j + 0.5) * dx
    nx, ny = c.ncell[0], c.ncell[1]
    holes = [(o[0] + w.p0[0] * dx, o[1] + w.p0[1] * dx) for w in (W["agg"], W["vic"])]
    disc = {(i, j) for i in range(nx) for j in range(ny) if math.hypot(xc(i), yc(j)) < R}
    near = lambda f, h, r: math.hypot(xc(f[0]) - h[0], yc(f[1]) - h[1]) < r
    extra = F - disc
    missing = {f for f in disc - F}
    stray = {f for f in missing if not any(near(f, h, 3 * EXPECTED["hole_r"]) for h in holes)}      # missing faces far from every wire
    log.check(not extra, "cap lies inside the disc of radius 400 mm (nothing outside the cylinder)", f"{len(extra)} faces outside")
    log.check(not stray, "cap is a complete disc except round the wires (no other opening)", f"{len(stray)} faces missing away from the wires")
    gone = []
    for name, h in zip(("aggressor", "victim"), holes):
        g = [f for f in missing if near(f, h, 3 * EXPECTED["hole_r"])]
        gone.append(len(g))
        r_out = max((math.hypot(xc(f[0]) - h[0], yc(f[1]) - h[1]) for f in g), default=float("nan"))
        log.check(len(g) > 0, f"hole round the {name} wire ({len(g)} faces removed, {len(g) * (dx * 1e3) ** 2:g} mm2; the 16 mm circle is 201 mm2)",
                  f"farthest removed face centre {r_out * 1e3:.1f} mm from the wire axis")
        log.check(len(g) == EXPECTED["hole_faces"], f"hole of the {name} wire has the {EXPECTED['hole_faces']} faces expected for a 16 mm hole on the 5 mm grid",
                  f"{len(g)} faces (4 faces = 11 mm, 12 = 19.5 mm equivalent diameter)", "WARN")
    # the wire must not touch the cap: no PEC face has a corner on the wire node
    touch = [f for w in (W["agg"], W["vic"]) for f in F if abs(f[0] + 0.5 - w.p0[0]) <= 0.5 and abs(f[1] + 0.5 - w.p0[1]) <= 0.5]
    log.check(not touch, "no cap face touches a wire (the wire passes through the hole)", f"{len(touch)} faces adjacent to a wire node")
    log.info("central cap", f"{len(F)} faces at z = {k * dx * 1e3:g} mm; nearest PEC face centre to a wire axis "
             f"{min(math.hypot(xc(f[0]) - h[0], yc(f[1]) - h[1]) for f in F for h in holes) * 1e3:.1f} mm")
    c.cap = SimpleNamespace(faces=F, hole_faces=tuple(gone))


def _boundaries_and_probes(c, log):
    inp, elements, coords, W = c.inp, c.elements, c.coords, c.W
    bnd = inp["boundary"]
    log.check(bnd["zLower"]["type"] == "pec" and bnd["zUpper"]["type"] == "pec",
              "z faces are PEC (end walls: wire ends sit on them)", f"{bnd['zLower']['type']}/{bnd['zUpper']['type']}")
    c.bnd_xy = {k: bnd[k]["type"] for k in ("xLower", "xUpper", "yLower", "yUpper")}
    # semba-fdtd (smbjson.F90, labelToBoundaryType) matches the type with a case-sensitive `select case`: "PML" or
    # "Pml" is silently not recognised and the face is NOT absorbing (the Report then says "no CPML Borders found").
    log.check(all(v in ("mur", "pml") for v in c.bnd_xy.values()),
              "x/y faces are open: exactly lowercase 'mur' or 'pml' (other spellings are ignored by the solver)", f"{c.bnd_xy}")
    log.check(all(v == "pml" for v in c.bnd_xy.values()), "x/y faces are PML (convention of c1, c2 and c4)",
              f"{c.bnd_xy}", "WARN")
    log.check(c.gen["field"] == "voltage" and c.gen_pos == W["agg"].p0,
              "generator is a voltage source at the aggressor near end", f"field = {c.gen['field']}, node {c.gen_pos}")
    c.PROBES = {}                                    # role -> probe name, e.g. "vic_near" -> "NE probe"
    for pr in inp["probes"]:
        p = coords[elements[pr["elementIds"][0]]["coordinateIds"][0]]
        for key, w in W.items():
            if p[0] == w.p0[0] and p[1] == w.p0[1] and p[2] in (w.p0[2], w.p1[2]):
                c.PROBES[f"{key}_{'near' if p[2] == w.p0[2] else 'far'}"] = pr["name"]
    log.check(set(c.PROBES) == set(ROLES) and len(inp["probes"]) == 4
              and all(pr["field"] == "current" for pr in inp["probes"]),
              "four current probes: aggressor near/far, victim near/far", f"{c.PROBES}")


def _excitation(c, log):
    gen = c.gen
    exc_path = c.WORK / gen["magnitudeFile"]
    if not exc_path.exists():
        exc_path = find_file(c.HERE, gen["magnitudeFile"])
    assert exc_path is not None, f"excitation file {gen['magnitudeFile']} not found next to {c.case_path.name}"
    exc = np.loadtxt(exc_path)
    c.exc = exc
    c.source = lambda t: np.interp(t, exc[:, 0], exc[:, 1], left=0.0, right=0.0)
    c.s_pk = exc[:, 1].max()
    c.t0 = exc[np.argmax(exc[:, 1]), 0]
    c.sigma = math.sqrt(np.sum(exc[:, 1] * (exc[:, 0] - c.t0) ** 2) / np.sum(exc[:, 1]))
    log.check(abs(c.s_pk - 1.0) < 1e-9 and exc[0, 1] < 1e-6, "excitation: 1 V peak, starts at ~0 (no step)",
              f"peak {c.s_pk:g} V at {c.t0 * 1e9:.2f} ns, first sample {exc[0, 1]:.1e}")
    log.check(abs(c.t0 - 15e-9) < 1e-12 and abs(c.sigma - 2.5e-9) < 0.05e-9,
              "source is the tutorial pulse (t0 = 15 ns, sigma = 2.5 ns)", f"{c.t0 * 1e9:.2f} / {c.sigma * 1e9:.2f} ns",
              "WARN")
    log.info("excitation", f"{exc_path.name}: t0 = {c.t0 * 1e9:.2f} ns, sigma = {c.sigma * 1e9:.2f} ns, "
                           f"file length {exc[-1, 0] * 1e9:.0f} ns")
    f_ax = np.fft.rfftfreq(1 << 16, exc[1, 0] - exc[0, 0])
    spec_db = 20 * np.log10(np.abs(np.fft.rfft(exc[:, 1], 1 << 16)) / np.abs(np.fft.rfft(exc[:, 1], 1 << 16))[0] + 1e-30)
    f_at = lambda db: f_ax[np.argmax(spec_db < -db)]
    log.info("excitation spectrum",
             f"-3 dB at {f_at(3) / 1e6:.0f} MHz, -10 dB at {f_at(10) / 1e6:.0f} MHz, "
             f"-20 dB at {f_at(20) / 1e6:.0f} MHz, -40 dB at {f_at(40) / 1e6:.0f} MHz "
             f"(100 MHz: {np.interp(1e8, f_ax, spec_db):.1f} dB)")


def _time_and_references(c, log):
    """Time step / window against the solver limit, and the analytic reference (inductance matrix, physical radius)."""
    inp = c.inp
    c.T = c.length / C0                                          # one-way delay (s)
    dt_json, n_json = inp["general"]["timeStep"], inp["general"]["numberOfSteps"]
    window_json = dt_json * n_json
    c.plan = plan = solver_time_plan(dt_json, n_json, c.dx)      # what semba-fdtd will really run (c4_common)
    c.dt_solver = plan.dt_limit                                  # largest dt semba-fdtd accepts without correcting it
    log.check(not plan.corrected, "timeStep within the solver limit",
              f"json {dt_json:.4e} s, limit {plan.dt_limit:.4e} s (0.8 dt_CFL); "
              + (f"semba-fdtd will correct dt to {plan.dt:.4e} s and run {plan.n_final} steps = "
                 f"{plan.t_final * 1e9:.4f} ns (json: {n_json} steps = {window_json * 1e9:.4f} ns)"
                 if plan.corrected else f"kept: {n_json} steps = {window_json * 1e9:.4f} ns"), "WARN")

    # analytic reference: the PHYSICAL radius only, no fitted r_eff. L = wire pair inside the closed cylinder (the same as case C: the
    # analytic line knows nothing about the central cap, so the C -> D difference of the FDTD results is the cap, see c4_cd)
    R_cyl = EXPECTED["cyl_R"]
    c.refs = {"physical radius": c.radius}
    c.primary = "physical radius"
    c.L = {k: lmat([(c.x[0], c.yw), (c.x[1], c.yw)], r, R=R_cyl) for k, r in c.refs.items()}
    c.Zc_r = C0 * c.L[c.primary][0, 0]                           # analytic Zc of one wire inside the cylinder, physical radius
    c.matched = all(abs(r - c.Zc_r) / c.Zc_r < MATCH_TOL for r in c.R)
    c.window_need = c.t0 + 2 * c.T + 4 * c.sigma                 # pulse + one round trip + tail
    need = c.window_need if c.matched else WINDOW_MISMATCHED
    c.window_req = need                                          # what the results must cover
    log.check(window_json >= need * 0.999,
              "simulated window holds the first echo" if c.matched else "simulated window is the 300 ns of the tutorial",
              f"{window_json * 1e9:.1f} ns, needed {need * 1e9:.1f} ns")
    dt_exc = c.exc[1, 0] - c.exc[0, 0]
    log.check(c.exc[-1, 0] >= window_json - 2 * dt_exc,
              "the .exc file covers the whole simulated window (otherwise the source is cut or zero)",
              f"file ends at {c.exc[-1, 0] * 1e9:.1f} ns, window {window_json * 1e9:.1f} ns")

    gam = (c.R[0] - c.Zc_r) / (c.R[0] + c.Zc_r)
    if c.matched:
        log.check(True, "terminals equal the analytic Zc of the physical radius within 2 % (the analytic line is then matched)",
                  f"R = {c.R[0]:g} ohm, Zc = {c.Zc_r:.1f} ohm")
    else:
        log.info("terminals vs analytic Zc (physical radius)",
                 f"R = {c.R[0]:g} ohm, Zc = {c.Zc_r:.1f} ohm: mismatched (Gamma = {gam:+.3f} at every end); "
                 f"the line rings and the analytic line has the same echoes")
    log.check(abs(c.h - EXPECTED["height_mesh"]) < 1e-9 and abs(c.length - EXPECTED["length"]) < 1e-9
              and abs(c.sep - EXPECTED["sep"]) < 1e-9 and abs(c.radius - EXPECTED["radius"]) < 1e-12,
              "geometry as expected (c4_common.EXPECTED)", f"h = {c.h * 1e3:g} mm, s = {c.sep * 1e3:g} mm, L = {c.length:g} m, "
              f"r = {c.radius * 1e3:g} mm", "WARN")
    log.info("input", f"R = {c.R} ohm, h = {c.h * 1e3:g} mm, s = {c.sep * 1e3:g} mm, L = {c.length:g} m, "
                      f"r = {c.radius * 1e3:g} mm, T = {c.T * 1e9:.3f} ns, cylinder R = {R_cyl * 1e3:g} mm")
    for k, r in c.refs.items():
        log.info("analytic reference (cylinder)", f"{k}: r = {r * 1e3:.4f} mm, Zc single = {c.Zc_r:.1f} ohm, "
                 f"l11/l12 = {c.L[k][0, 0] * 1e6:.3f}/{c.L[k][0, 1] * 1e6:.3f} uH/m (no cap in the analytic line)")
