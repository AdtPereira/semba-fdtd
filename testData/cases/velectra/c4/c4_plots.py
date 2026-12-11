"""Three figures of case D (c4), two or three vertical panels each (same style as c1 to c3):
plot_time:    aggressor currents (mA) and NE/FE voltages (mV) against the analytic MTL of the cylinder, and case C (no cap).
plot_db:      transfer functions |V/V_S| (dB) against the MTL and case C, and the ring-down of the four currents (dB).
plot_compare: c4_vs_c3.png, the effect of the central cap: NE/FE voltages of C and D, their difference D - C (mV) and the change
              of |H| (dB, D - C). Needs the c3 results; without them nothing is drawn.
Style in every panel: case D semba-fdtd = solid line (near / NE C0, far / FE C1); analytic MTL, physical radius = dotted
(near / NE black, far / FE gray); case C (c3, FDTD, no cap) thin solid C4 (NE / near) and C5 (FE / far). The ring-down panel has no
reference: the four currents are C0..C3."""
import matplotlib.pyplot as plt
import numpy as np

from c4_analytic import mtl_transfer
from c4_common import BAND, LATE_START, ROLES

dB = lambda x: 20 * np.log10(np.abs(x) + 1e-30)


def plot_time(case, cal, xt, curves, t, I, out_png, cd=None):
    c = case
    prim = curves[c.primary]
    xmax = min(80.0, 1e9 * t[-1])
    fig, ax = plt.subplots(2, 1, figsize=(8, 7))

    a = ax[0]
    if cd is not None and "agg_near" in cd.I_on_t:
        a.plot(1e9 * t, 1e3 * cd.I_on_t["agg_near"], color="C4", lw=1.0, label="case C semba-fdtd near")
        a.plot(1e9 * t, 1e3 * cd.I_on_t["agg_far"], color="C5", lw=1.0, label="case C semba-fdtd far")
    a.plot(1e9 * t, 1e3 * I["agg_near"], "C0", lw=1.5, label="case D semba-fdtd near")
    a.plot(1e9 * t, 1e3 * I["agg_far"], "C1", lw=1.5, label="case D semba-fdtd far")
    a.plot(1e9 * t, 1e3 * prim["agg_near"], "k:", lw=2, label="analytic cylinder near")
    a.plot(1e9 * t, 1e3 * prim["agg_far"], ":", color="gray", lw=2, label="analytic far")
    a.set_ylabel("I (mA)")
    a.set_title(f"Case D, {c.name}: aggressor currents, R = {c.R[0]:g} ohm; "
                f"delay {cal.delay * 1e9:.2f} ns, Zc = {cal.Zc_meas:.1f} ohm", fontsize=10)

    a = ax[1]
    if cd is not None:
        a.plot(1e9 * cd.t, 1e3 * cd.V_NE, color="C4", lw=1.0, label="case C semba-fdtd NE")
        a.plot(1e9 * cd.t, 1e3 * cd.V_FE, color="C5", lw=1.0, label="case C semba-fdtd FE")
    a.plot(1e9 * t, 1e3 * xt.V["NE"], "C0", lw=1.5, label="case D semba-fdtd NE")
    a.plot(1e9 * t, 1e3 * xt.V["FE"], "C1", lw=1.5, label="case D semba-fdtd FE")
    a.plot(1e9 * t, -1e3 * c.R[2] * prim["vic_near"], "k:", lw=2, label="analytic NE")
    a.plot(1e9 * t, 1e3 * c.R[3] * prim["vic_far"], ":", color="gray", lw=2, label="analytic FE")
    a.set_ylabel("V (mV)")
    a.set_title(f"Victim: NE = {xt.Vp[0] * 1e3:+.2f} mV, FE = {xt.Vp[1] * 1e3:+.2f} mV"
                + (f"  (C -> D {100 * cd.dpk[0]:+.1f} % / {100 * cd.dpk[1]:+.1f} %)" if cd is not None else ""), fontsize=10)

    for a_ in ax:
        a_.set_xlim(0, xmax)
        a_.set_xlabel("t (ns)")
        a_.grid(True, which="both", alpha=0.3)
        a_.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=130)
    plt.show()


def plot_db(case, tf, curves, t, I, out_png, cd=None):
    c = case
    fig, ax = plt.subplots(2, 1, figsize=(8, 7))

    a = ax[0]
    b = tf.band_all
    if cd is not None:
        m = (cd.f >= BAND[0]) & (cd.f <= BAND[1])
        a.plot(1e-6 * cd.f[m], dB(cd.H["NE"][m]), color="C4", lw=1.0, label="case C semba-fdtd NE")
        a.plot(1e-6 * cd.f[m], dB(cd.H["FE"][m]), color="C5", lw=1.0, label="case C semba-fdtd FE")
    a.plot(1e-6 * tf.f[b], dB(tf.H["NE"][b]), "C0", lw=1.5, label="case D semba-fdtd NE")
    a.plot(1e-6 * tf.f[b], dB(tf.H["FE"][b]), "C1", lw=1.5, label="case D semba-fdtd FE")
    fr = np.linspace(1e6, 200e6, 400)
    Hk = mtl_transfer(c, c.L[c.primary], fr)
    a.plot(1e-6 * fr, dB(Hk[0]), "k:", lw=2, label="analytic NE")
    a.plot(1e-6 * fr, dB(Hk[1]), ":", color="gray", lw=2, label="analytic FE")
    a.set_xscale("log")
    a.set_xlim(1, 200)
    a.set_ylim(-70, -10)
    a.set_xlabel("f (MHz)")
    a.set_ylabel("|V / V_S| (dB)")
    a.set_title("Transfer function (source spectrum above -40 dB; matched: FE reference ~ -85 dB, off scale)" if c.matched
                else "Transfer function (source spectrum above -40 dB)", fontsize=10)

    a = ax[1]
    for k, col in zip(ROLES, ("C0", "C1", "C2", "C3")):
        a.plot(1e9 * t, dB(I[k] / np.abs(I[k]).max() + 1e-12), col, lw=1.5, label=f"semba-fdtd I {k}")
    if not c.matched:
        a.axvline(1e9 * LATE_START, color="gray", ls=":")
    a.set_ylim(-100, 3)
    a.set_xlabel("t (ns)")
    a.set_ylabel("20 log10(|I| / own peak) (dB)")
    a.set_title("Ring-down of the mismatched line" if not c.matched
                else "Currents re own peak (matched ends: no ring-down)", fontsize=10)

    for a_ in ax:
        a_.grid(True, which="both", alpha=0.3)
        a_.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=130)
    plt.show()


def plot_compare(case, xt, tf, t, I, cd, out_png):
    """c4_vs_c3.png: the effect of the central cap, case D against case C (same grid, wires, terminals and source)."""
    if cd is None:
        print("plot_compare: case C results not found, c4_vs_c3.png not drawn")
        return
    c = case
    xmax = min(80.0, 1e9 * t[-1])
    fig, ax = plt.subplots(3, 1, figsize=(8, 10))

    a = ax[0]
    a.plot(1e9 * t, 1e3 * cd.V_on_t["NE"], color="C4", lw=1.0, label="case C (c3, no cap) NE")
    a.plot(1e9 * t, 1e3 * cd.V_on_t["FE"], color="C5", lw=1.0, label="case C (c3, no cap) FE")
    a.plot(1e9 * t, 1e3 * xt.V["NE"], "C0", lw=1.5, label="case D (c4, central cap) NE")
    a.plot(1e9 * t, 1e3 * xt.V["FE"], "C1", lw=1.5, label="case D (c4, central cap) FE")
    a.set_ylabel("V (mV)")
    a.set_xlim(0, xmax)
    a.set_xlabel("t (ns)")
    a.set_title(f"Victim voltages, {c.name}: NE {1e3 * xt.Vp[0]:+.2f} mV ({100 * cd.dpk[0]:+.1f} % against C), "
                f"FE {1e3 * xt.Vp[1]:+.2f} mV ({100 * cd.dpk[1]:+.1f} %)", fontsize=10)

    a = ax[1]
    a.plot(1e9 * t, 1e3 * (xt.V["NE"] - cd.V_on_t["NE"]), "C0", lw=1.5, label="NE, D - C")
    a.plot(1e9 * t, 1e3 * (xt.V["FE"] - cd.V_on_t["FE"]), "C1", lw=1.5, label="FE, D - C")
    a.axhline(0, color="k", lw=0.6)
    a.set_ylabel("D - C (mV)")
    a.set_xlim(0, xmax)
    a.set_xlabel("t (ns)")
    a.set_title("Effect of the central cap on the victim voltages (zero = no effect)", fontsize=10)

    a = ax[2]
    f, band = tf.f, tf.band
    for n, col in (("NE", "C0"), ("FE", "C1")):
        if c.matched and n == "FE":
            continue
        d = dB(tf.H[n][band]) - np.interp(f[band], cd.f, dB(cd.H[n]))
        a.plot(1e-6 * f[band], d, col, lw=1.5, label=f"|H_{n}|, D - C")
    a.axhline(0, color="k", lw=0.6)
    a.set_xscale("log")
    a.set_xlim(BAND[0] / 1e6, BAND[1] / 1e6)
    a.set_xlabel("f (MHz)")
    a.set_ylabel("D - C (dB)")
    a.set_title("Change of the transfer function (band without line-resonance nulls)", fontsize=10)

    for a_ in ax:
        a_.grid(True, which="both", alpha=0.3)
        a_.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=130)
    plt.show()
