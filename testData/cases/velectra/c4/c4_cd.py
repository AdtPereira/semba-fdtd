"""C -> D comparison: what changes when the central cap (PEC plate at z = 1000 mm, two holes for the wires) is added to case C.

The case C FDTD numbers come from the c3 case with the same name (50ohm -> c3/50ohm/c3_results.npz, matched ->
c3/matched/c3_results_matched.npz; keys t, V_NE, V_FE, I_*), from runs with the same grid, wires, terminals, source and window.
The analytic line (wire pair inside the cylinder, physical radius) knows nothing about the cap: its C -> D change is zero. So
the whole FDTD change is the effect of the cap, together with the staircase of the 16 mm hole (12 faces = 19.5 mm equivalent
diameter on the 5 mm grid) and the zero thickness of the cap. The offset of the thin-wire model cancels in the difference.
The change is the RESULT of case D, reported as INFO; the limits only catch a gross error: WARN above CD_WARN_PCT percent on a peak
(CD_WARN_DB dB on |H|), FAIL above CD_FAIL_PCT percent (CD_FAIL_DB dB): a cap without holes, a cap at the wrong z, a broken wire.
Matched case: the analytic FE is about 0, so only NE is compared; FE is reported in mV.
"""
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from c4_analytic import fft_setup, mtl_transfer
from c4_calibration import peak, peak_in
from c4_common import BAND, C0, C3_RESULTS, CD_FAIL_DB, CD_FAIL_PCT, CD_WARN_DB, CD_WARN_PCT, find_file


def find_c3(here, case):
    """Where case C left its results: C3_RESULTS (file path), else ../c3/<case>/ next to the c4 folder (testData/cases/velectra/c3),
    else c3/<case>/ inside it, else the case folder itself."""
    env = os.environ.get("C3_RESULTS")
    if env and Path(env).is_file():
        return Path(env)
    here, name = Path(here), C3_RESULTS[case.matched]
    try:                                   # c4/h100/50ohm -> c3/h100/50ohm (a case folder inside a sub-folder keeps its path)
        rel = Path(case.WORK).resolve().relative_to(here.resolve())
    except ValueError:
        rel = Path(case.name)
    for root in (here.parent / "c3" / rel, here / "c3" / rel, case.WORK):
        if root.is_dir():
            f = find_file(root, name)
            if f is not None:
                return f
    return None


def load_c3(here, case, log):
    """Case C results of the same case name, or None (WARN) if they are found nowhere (see find_c3)."""
    f = find_c3(here, case)
    if f is None:
        log.check(False, f"case C results ({C3_RESULTS[case.matched]}) found for the C -> D comparison",
                  f"not found in the c3 folder of the same case ({Path(here).parent / 'c3'}/...) or C3_RESULTS; "
                  f"set C3_RESULTS=/path/to/{C3_RESULTS[case.matched]}", "WARN")
        return None
    log.info("case C results", f"{f}")
    d = np.load(f)
    return SimpleNamespace(path=f, t=d["t"], V_NE=d["V_NE"], V_FE=d["V_FE"],
                           I={k: d[f"I_{k}"] for k in ("agg_near", "agg_far", "vic_near", "vic_far") if f"I_{k}" in d})


def compare_with_c3(case, cal, xt, tf, t, I, c3, log):
    """Peak change C -> D, impedance seen by the source, and transfer-function change. Returns None without case C.
    Call after compare_transfer: tf.band then excludes the line-resonance nulls."""
    if c3 is None:
        return None
    c = case
    dB = lambda x: 20 * np.log10(np.abs(x) + 1e-30)

    # --- peaks (the analytic change is zero: same cylinder, same terminals)
    c_ne, c_fe = peak(c3.t, c3.V_NE)[1], -peak(c3.t, -c3.V_FE)[1]
    f_ne, f_fe = xt.Vp[0] / c_ne - 1, xt.Vp[1] / c_fe - 1
    print("\nC -> D change (central cap)           NE peak C -> D (mV)        change     FE peak C -> D (mV)        change")
    print(f"  {'semba-fdtd':34s} {c_ne * 1e3:+8.3f} -> {xt.Vp[0] * 1e3:+8.3f}   {100 * f_ne:+7.2f} %   "
          f"{c_fe * 1e3:+8.3f} -> {xt.Vp[1] * 1e3:+8.3f}   {100 * f_fe:+7.2f} %")
    log.info("C -> D change of the NE peak", f"{c_ne * 1e3:+.3f} -> {xt.Vp[0] * 1e3:+.3f} mV ({100 * f_ne:+.2f} %)")
    for name, f_, kind in (("NE", f_ne, "NE"), ("FE", f_fe, "FE")):
        if c.matched and name == "FE":
            log.info("FE peak in C and in D (matched: the analytic FE is about 0)", f"{c_fe * 1e3:+.3f} -> {xt.Vp[1] * 1e3:+.3f} mV")
            continue
        if name == "FE":
            log.info("C -> D change of the FE peak", f"{c_fe * 1e3:+.3f} -> {xt.Vp[1] * 1e3:+.3f} mV ({100 * f_fe:+.2f} %)")
        log.check(abs(f_) * 100 < CD_WARN_PCT, f"C -> D change of the {name} peak below {CD_WARN_PCT:g} % (the analytic change is 0)",
                  f"{100 * f_:+.2f} %", "WARN")
        log.check(abs(f_) * 100 < CD_FAIL_PCT, f"C -> D change of the {name} peak below {CD_FAIL_PCT:g} % (gross-error band)",
                  f"{100 * f_:+.2f} %")

    # --- impedance seen by the source (V_S / I - R_S) in C and in D
    if "agg_near" in c3.I:
        tp, Ip = peak_in(c3.t, c3.I["agg_near"], 0.0, c.t0 + c.T)
        zc_c = float(c.source(tp)) / Ip - c.R[0]
        zc_d = cal.Zc_meas
        log.info("impedance seen by the source, C -> D", f"semba-fdtd {zc_c:.1f} -> {zc_d:.1f} ohm ({100 * (zc_d / zc_c - 1):+.2f} %); "
                 f"analytic one wire {C0 * c.L[c.primary][0, 0]:.1f} ohm in both")

    # --- transfer function
    fb = fft_setup(c3.t)[1]
    nfb = fft_setup(c3.t)[0]
    S = np.fft.rfft(c.source(c3.t), nfb)
    HC = {"NE": np.fft.rfft(c3.V_NE, nfb) / np.where(S == 0, 1e-30, S), "FE": np.fft.rfft(c3.V_FE, nfb) / np.where(S == 0, 1e-30, S)}
    band = tf.band
    f = tf.f[band]
    for n in ("NE", "FE"):
        if c.matched and n == "FE":
            continue
        d_fd = dB(tf.H[n][band]) - np.interp(f, fb, dB(HC[n]))
        log.info(f"C -> D change of |H_{n}| (dB)", f"{BAND[0] / 1e6:g}-{BAND[1] / 1e6:g} MHz: mean {d_fd.mean():+.2f}, "
                 f"max {abs(d_fd).max():.2f} dB at {f[np.argmax(abs(d_fd))] / 1e6:.1f} MHz")
        log.check(abs(d_fd).max() < CD_WARN_DB, f"C -> D change of |H_{n}| below {CD_WARN_DB:g} dB ({BAND[0] / 1e6:g}-{BAND[1] / 1e6:g} MHz, "
                  f"resonance nulls skipped)", f"max {abs(d_fd).max():.2f} dB", "WARN")
        log.check(abs(d_fd).max() < CD_FAIL_DB, f"C -> D change of |H_{n}| below {CD_FAIL_DB:g} dB (gross-error band)",
                  f"max {abs(d_fd).max():.2f} dB")
    # case C curves on the time axis of case D, for the figures
    Vi = {"NE": np.interp(t, c3.t, c3.V_NE), "FE": np.interp(t, c3.t, c3.V_FE)}
    Ii = {k: np.interp(t, c3.t, v) for k, v in c3.I.items()}
    return SimpleNamespace(t=c3.t, V_NE=c3.V_NE, V_FE=c3.V_FE, V_on_t=Vi, I_on_t=Ii, f=fb, H=HC, dpk=(f_ne, f_fe))
