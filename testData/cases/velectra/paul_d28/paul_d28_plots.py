"""Two figures of Paul D.28, each with two vertical panels (same style as c1, c2 and c3):
plot_time: generator-wire currents (mA) and NE/FE voltages (mV) against the analytic MTL.
plot_db:   transfer functions |V/V_S| (dB) against the MTL, and the ring-down of the four currents (dB).
Only two curves are compared: semba-fdtd = solid line (near / NE C0, far / FE C1) and the analytic MTL with the PHYSICAL radius
(plus the inductance of the 20 mm risers) = dotted (near / NE black, far / FE gray). The transfer-function panel uses the analytic
response cut at the same 200 ns record as the FDTD (the mismatched line is still ringing at its end). The ring-down panel has no
reference: the four currents are C0..C3."""
import matplotlib.pyplot as plt
import numpy as np

from paul_d28_common import LATE_START, ROLES


def plot_time(case, cal, xt, curves, t, I, out_png, show=True):
    c = case
    prim = curves[c.primary]
    tn = 1e9 * t
    fig, ax = plt.subplots(2, 1, figsize=(8, 7))

    a = ax[0]
    a.plot(tn, 1e3 * I["agg_near"], "C0", lw=1.5, label="semba-fdtd near")
    a.plot(tn, 1e3 * I["agg_far"], "C1", lw=1.5, label="semba-fdtd far")
    a.plot(tn, 1e3 * prim["agg_near"], "k:", lw=2, label="analytic near")
    a.plot(tn, 1e3 * prim["agg_far"], ":", color="gray", lw=2, label="analytic far")
    a.set_ylabel("I (mA)")
    a.set_title(f"Paul D.28, {c.name}: generator-wire currents, R = {c.R[0]:g} ohm; "
                f"delay {cal.delay * 1e9:.2f} ns, Zin = {cal.Zin:.1f} ohm", fontsize=10)

    a = ax[1]
    a.plot(tn, 1e3 * xt.V["NE"], "C0", lw=1.5, label="semba-fdtd NE")
    a.plot(tn, 1e3 * xt.V["FE"], "C1", lw=1.5, label="semba-fdtd FE")
    a.plot(tn, -1e3 * c.R[2] * prim["vic_near"], "k:", lw=2, label="analytic NE")
    a.plot(tn, 1e3 * c.R[3] * prim["vic_far"], ":", color="gray", lw=2, label="analytic FE")
    a.set_ylabel("V (mV)")
    a.set_title(f"Receptor wire: NE = {xt.Vp[0] * 1e3:+.2f} mV, FE = {xt.Vp[1] * 1e3:+.2f} mV (extremes)", fontsize=10)

    for a_ in ax:
        a_.set_xlim(0, min(200.0, tn[-1]))
        a_.set_xlabel("t (ns)")
        a_.grid(True, which="both", alpha=0.3)
        a_.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=130)
    if show:
        plt.show()
    plt.close(fig)


def plot_db(case, tf, curves, t, I, out_png, show=True):
    c = case
    dB = lambda x: 20 * np.log10(np.abs(x) + 1e-30)
    fig, ax = plt.subplots(2, 1, figsize=(8, 7))

    a = ax[0]
    b = tf.band_all
    a.plot(1e-6 * tf.f[b], dB(tf.H["NE"][b]), "C0", lw=1.5, label="semba-fdtd NE")
    a.plot(1e-6 * tf.f[b], dB(tf.H["FE"][b]), "C1", lw=1.5, label="semba-fdtd FE")
    a.plot(1e-6 * tf.f[b], dB(tf.Hm["NE"][b]), "k:", lw=2, label="analytic NE")
    a.plot(1e-6 * tf.f[b], dB(tf.Hm["FE"][b]), ":", color="gray", lw=2, label="analytic FE")
    a.set_xscale("log")
    # a.set_xlim(1, 200)
    a.set_ylim(-75, -20)
    a.set_xlabel("f (MHz)")
    a.set_ylabel("|V / V_S| (dB)")
    a.set_title("Transfer function (source spectrum above -40 dB; analytic cut at the same 200 ns record)", fontsize=10)

    a = ax[1]
    tn = 1e9 * t
    for k, col in zip(ROLES, ("C0", "C1", "C2", "C3")):
        a.plot(tn, dB(I[k] / np.abs(I[k]).max() + 1e-12), col, lw=1.5, label=f"semba-fdtd I {k}")
    a.axvline(1e9 * LATE_START, color="gray", ls=":")
    a.set_xlim(0, min(200.0, tn[-1]))
    a.set_ylim(-100, 3)
    a.set_xlabel("t (ns)")
    a.set_ylabel("20 log10(|I| / own peak) (dB)")
    a.set_title("Ring-down of the mismatched line (the 200 ns record ends before it has died)", fontsize=10)

    for a_ in ax:
        a_.grid(True, which="both", alpha=0.3)
        a_.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=130)
    if show:
        plt.show()
    plt.close(fig)
