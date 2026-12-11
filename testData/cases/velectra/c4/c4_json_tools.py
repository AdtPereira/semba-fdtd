"""Tools for case C4 (c3 + the central cap with two holes). Two sub-commands, both read the c3 JSON of the same case:

  python c4_json_tools.py make  <c3.fdtd.json> <out c4.fdtd.json>   adds the central cap to a copy of the c3 JSON (reference file)
  python c4_json_tools.py check <c3.fdtd.json> <c4.fdtd.json>       compares a c4.fdtd.json exported by Elemwave with the c3 one

The cap is a PEC surface at z = 1000 mm (k = 200): the disc of radius 400 mm with a hole of diameter 16 mm round each wire.
The mesher rule was read from the end disc of c3 (k = 0): a face (i, j) of the plane is meshed when the distance from its centre to
the axis is below 400 mm (reproduced exactly, 20108 faces). The same rule is assumed for the holes (a face is removed when its
centre is within 8 mm of the wire axis); check it against the file that Elemwave writes. The output of 'make' is a reference to
compare with, not a replacement for the FreeCAD model."""
import json
import math
import sys
from pathlib import Path

import numpy as np

R_CYL, R_HOLE, K_CAP, WALL_MAT = 0.400, 0.008, 200, 1


def cap_faces(grid, wires):
    """Set of faces (i, j) of the plane k = K_CAP: disc of radius R_CYL minus the holes round the wires (node coordinates)."""
    o, d = grid["origin"], grid["steps"]["x"][0]
    nx, ny, _ = grid["numberOfCells"]
    xc = lambda i: o[0] + (i + 0.5) * d
    yc = lambda j: o[1] + (j + 0.5) * d
    holes = [(o[0] + i * d, o[1] + j * d) for i, j in wires]
    faces, removed = set(), set()
    for i in range(nx):
        for j in range(ny):
            if math.hypot(xc(i), yc(j)) < R_CYL:
                if any(math.hypot(xc(i) - hx, yc(j) - hy) < R_HOLE for hx, hy in holes):
                    removed.add((i, j))
                else:
                    faces.add((i, j))
    return faces, removed


def to_intervals(faces, k):
    """Runs along i for each j: [[i_end, j + 1, k], [i_start, j, k]] (the layout of the c3 cylinder)."""
    rows = {}
    for i, j in faces:
        rows.setdefault(j, []).append(i)
    iv = []
    for j in sorted(rows):
        s = sorted(rows[j])
        a = p = s[0]
        for i in s[1:]:
            if i != p + 1:
                iv.append([[p + 1, j + 1, k], [a, j, k]])
                a = i
            p = i
        iv.append([[p + 1, j + 1, k], [a, j, k]])
    return iv


def resolved(j):
    """Sources, probes and cables with the element ids replaced by the element name and its coordinates (the ids are renumbered when an element is added)."""
    m = j["mesh"]
    co = {c["id"]: tuple(c["relativePosition"]) for c in m["coordinates"]}
    el = {e["id"]: e for e in m["elements"]}
    def res(ids):
        return sorted((el[i]["name"], tuple(co[c] for c in el[i]["coordinateIds"])) for i in ids)
    out = {"sources": [], "probes": [], "cables": []}
    for key in ("sources", "probes"):
        for it in j.get(key, []):
            d = {k: v for k, v in it.items() if k != "elementIds"}
            out[key].append((json.dumps(d, sort_keys=True), res(it["elementIds"])))
    for it in j["materialAssociations"]:
        if it.get("type") == "cable":
            d = {k: v for k, v in it.items() if k != "elementIds"}
            out["cables"].append((json.dumps(d, sort_keys=True), res(it["elementIds"])))
    return out


def wire_nodes(j):
    m = j["mesh"]
    co = {c["id"]: c["relativePosition"] for c in m["coordinates"]}
    return sorted({(co[i][0], co[i][1]) for e in m["elements"] if e["type"] == "polyline" for i in e["coordinateIds"]})


def make(src, dst):
    j = json.loads(Path(src).read_text())
    wires = wire_nodes(j)
    faces, removed = cap_faces(j["mesh"]["grid"], wires)
    new_id = max(e["id"] for e in j["mesh"]["elements"]) + 1
    j["mesh"]["elements"].append({"id": new_id, "name": "CentralCap", "type": "cell", "intervals": to_intervals(faces, K_CAP)})
    for a in j["materialAssociations"]:
        if a.get("materialId") == WALL_MAT and "type" not in a:
            a["elementIds"].append(new_id)
    Path(dst).write_text(json.dumps(j, indent=2))
    print(f"{dst}: element {new_id} 'CentralCap' at k = {K_CAP} (z = {K_CAP * j['mesh']['grid']['steps']['z'][0] * 1e3:g} mm), "
          f"{len(faces)} faces, {len(removed)} faces removed round the wires {wires} ({len(removed) / len(wires):g} per hole)")


def pec_faces_at_k(j, k):
    F = set()
    pec_ids = {a["materialId"]: a["elementIds"] for a in j["materialAssociations"] if "type" not in a}
    ids = [i for m, l in pec_ids.items() if next(x for x in j["materials"] if x["id"] == m)["type"] == "pec" for i in l]
    for e in j["mesh"]["elements"]:
        if e["id"] in ids and e["type"] == "cell":
            for a, b in e["intervals"]:
                if a[2] == k and b[2] == k:
                    for i in range(min(a[0], b[0]), max(a[0], b[0])):
                        for jj in range(min(a[1], b[1]), max(a[1], b[1])):
                            F.add((i, jj))
    return F


def check(c3, c4):
    a, b = json.loads(Path(c3).read_text()), json.loads(Path(c4).read_text())
    ok = True
    def rep(good, name, detail=""):
        nonlocal ok
        ok &= bool(good)
        print(f"[{'PASS' if good else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))
    for key in ("general", "boundary"):
        rep(a[key] == b[key], f"{key} equal to c3", "" if a[key] == b[key] else f"c3 {a[key]} / c4 {b[key]}")
    rep(a["mesh"]["grid"] == b["mesh"]["grid"], "grid equal to c3 (cells, step, origin)")
    rep(a["materials"] == b["materials"], "materials and terminals equal to c3")
    ra, rb = resolved(a), resolved(b)
    rep(ra["sources"] == rb["sources"] and ra["probes"] == rb["probes"], "source and probes equal to c3 (compared by node positions, not by element ids)")
    rep(ra["cables"] == rb["cables"], "cables (terminals and wire ends) equal to c3")
    wa, wb = wire_nodes(a), wire_nodes(b)
    rep(wa == wb, "wire nodes equal to c3", f"{wb}")
    for t in ("polyline",):
        pa = [e for e in a["mesh"]["elements"] if e["type"] == t]
        pb = [e for e in b["mesh"]["elements"] if e["type"] == t]
        rep(len(pa) == len(pb), f"{t} count equal to c3", f"{len(pa)} / {len(pb)}")
    # the cylinder wall must be the same set of faces at every k used by c3
    for k in (0, 400):
        rep(pec_faces_at_k(a, k) == pec_faces_at_k(b, k), f"PEC faces at k = {k} (end discs) equal to c3")
    fa, fb = pec_faces_at_k(a, K_CAP), pec_faces_at_k(b, K_CAP)
    rep(not fa, "c3 has no PEC at k = 200 (no cap)")
    rep(len(fb) > 0, f"c4 has a PEC surface at k = {K_CAP} (z = 1000 mm)", f"{len(fb)} faces")
    if fb:
        ref, removed = cap_faces(b["mesh"]["grid"], wb)
        missing, extra = ref - fb, fb - ref
        rep(not extra, "no cap face outside the expected disc minus holes", f"{len(extra)} extra faces")
        rep(not missing, "no expected face missing (the disc is complete)", f"{len(missing)} missing faces")
        o, d = b["mesh"]["grid"]["origin"], b["mesh"]["grid"]["steps"]["x"][0]
        for (i, jn) in wb:
            hx, hy = o[0] + i * d, o[1] + jn * d
            around = [(ii, jj) for ii in range(i - 6, i + 6) for jj in range(jn - 6, jn + 6)
                      if math.hypot(o[0] + (ii + .5) * d - hx, o[1] + (jj + .5) * d - hy) < 0.03]
            hole = [f for f in around if f not in fb]
            ext = max(math.hypot(o[0] + (ii + .5) * d - hx, o[1] + (jj + .5) * d - hy) for ii, jj in hole) if hole else float("nan")
            rep(len(hole) > 0, f"hole round the wire at node ({i}, {jn}): {len(hole)} faces removed "
                f"({len(hole) * (d * 1e3) ** 2:g} mm2 against {math.pi * (R_HOLE * 1e3) ** 2:.0f} mm2 of the 16 mm circle)",
                f"farthest removed face centre {ext * 1e3:.1f} mm from the axis")
    print("\nALL PASS" if ok else "\nFAILED items above")
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "make":
        make(sys.argv[2], sys.argv[3])
    elif len(sys.argv) == 4 and sys.argv[1] == "check":
        sys.exit(check(sys.argv[2], sys.argv[3]))
    else:
        print(__doc__)
