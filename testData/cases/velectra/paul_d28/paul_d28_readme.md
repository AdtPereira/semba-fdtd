# paul_d28 - Paul, Example 9.2 / Fig. D.28: two wires over a ground plane (NEXT / FEXT)

The textbook benchmark of the cross-talk validation ladder (Velectra project, issue #5). Paul, *Introduction to Electromagnetic
Compatibility*, 3rd ed., Appendix D.4.1, Fig. D.28. It was the first case built (October 2026, "Exemplo 9.2"); this version brings
its tests, validation and graphics to the level of the cases A, B and C (`c1`, `c2`, `c3`). It replaces `paul_d28_prepost.py`
(a run-and-plot script with no checks, now in `old/`).

All text in this document and in the scripts is in English.

## 1. Setup

| Item | Value |
|---|---|
| Wires | two bare #20 AWG, r = 16 mil = 0.4064 mm, h = s = 20 mm, line 4.674 m (x = 102 to 4776 mm, y = 190 and 210 mm) |
| Risers | each wire goes up 20 mm from the plane at both ends (polyline: base near, top near, top far, base far) |
| Plane | PEC cell interval at k = 0 over the whole x-y footprint, lower z face PEC |
| Grid | graded, 247 x 30 x 15 cells (0.278 Mcells with the PML): 6 mm along the line near the ends, growing to 24 mm; 5 mm across near the wires |
| Boundaries | PML on the five other faces (4 to 5 h of margin) |
| Terminals | 50 ohm series resistors at the four bases |
| Source | 1 V trapezoid, 12.5 / 7.5 / 12.5 ns (book: `PULSE (0 1 0 12.5N 12.5N 7.5N 1000N)`), file `paul_d28.exc`, 0 to 200 ns, 0.05 ns step |
| Probes | four wire-current probes at the tops of the risers: generator wire near / far (`Wire probe001`, `003`), receptor wire near / far (`002`, `004`) |
| Window | 200 ns (book: `.TRAN .2N 200N`) |
| Wire model | MTLN wires: the only wire model of this solver build (confirmed 2026-11-17) |

Roles (generator wire, receptor wire, which probe is where) are found from positions in the JSON, not from names. Voltage
conventions (current positive along the polyline): `V_NE = -R_NE * I_vic,near`, `V_FE = +R_FE * I_vic,far`.

## 2. Files

Same layout as c1, c2 and c3: one copy of the code, one subfolder per case.

```
paul_d28/
  paul_d28.py ... paul_d28_selftest.py   the code (below)
  paul_d28_readme.md                     this file
  50ohm/                                 the book's case (the only case so far); select it with D28_CASE
    paul_d28.fdtd.json, paul_d28.exc     the input (JSON from Elemwave, trapezoid source)
    paul_d28.FCStd                       the FreeCAD model of the case
    paul_d28.fdtd_*.dat / _Report.txt / _Energy.dat / _Warnings.txt / _stdout.log, *.cm, spinit   solver output
    paul_d28_results.npz, paul_d28_time.png, paul_d28_db.png   results of the analysis
  old/                                   paul_d28_prepost.py (replaced by this version), the FreeCAD backup, paul_d28_6panels.png (figure of the first version)
```

| File | Role |
|---|---|
| `paul_d28.py` | Orchestrator, cell by cell (`# %%`). No logic of its own. |
| `paul_d28_common.py` | Constants and tolerances, the book's numbers, `Log`, `find_file`, `repo_paths`, `solver_time_plan`. |
| `paul_d28_input.py` | Static check of the JSON and the `.exc`; roles from positions; the three analytic references. |
| `paul_d28_solver.py` | Run plan, run with progress bar and ETA, clean stop, probe loading (same code as c3). |
| `paul_d28_calibration.py` | Generator wire on the first pass: 50 % edges, delay, Zin, effective radius, probe sign. |
| `paul_d28_crosstalk.py` | NE / FE voltages, extremes, plateaus, polarity, transfer functions, late-time tail. |
| `paul_d28_analytic.py` | MTL reference (exact in frequency), independent modal-bounce solution, book check, comparisons. |
| `paul_d28_solver_report.py` | Checks of `Energy.dat`, `Report.txt` and `Warnings.txt`. |
| `paul_d28_plots.py` | Two figures, two vertical panels each (section 5.1). |
| `paul_d28_make_exc.py` | Writes the trapezoid `.exc` (200 ns as in the book, or longer with `--window`). |
| `paul_d28_selftest.py` | Offline tests (section 6). |

## 3. Usage

```
python paul_d28.py             # case 50ohm: check the input, run semba-fdtd (about 2 to 3 min), analyse the result
python paul_d28.py --no-run    # check the input and analyse a run already made (takes seconds)
D28_CASE=50ohm python paul_d28.py    # the case is a subfolder of the code folder (or a path); 50ohm is the default
python paul_d28_selftest.py    # offline tests, no solver
```

For `--no-run` the case folder must already hold the four probe `.dat` files; `Energy.dat`, `Report.txt` and `Warnings.txt` are
optional. Environment variables: `SEMBA_EXE`, `REPO_ROOT`, `D28_NO_RUN=1`, `D28_CASE`, `D28_MCELLS_PER_S` (speed for the a-priori estimate).
Create `log = Log()` once and pass it to every check; "0 checks ran -> NOTHING WAS VALIDATED" means the log was empty.

Cells of `paul_d28.py`: 1 `load_case`; 2 `run_solver`; 3 `load_currents`; 4 `book_check`; 5 `calibrate`; 6 `crosstalk`;
7 `compare_with_mtl`; 8 `transfer_function`, `compare_transfer`, `late_time`; 9 `energy_check`, `report_check`;
10 `log.summary()`; 11 saves `paul_d28_results.npz` in the case folder; 12 writes `paul_d28_time.png` and `paul_d28_db.png` there.

## 4. The reference

As in c1, c2 and c3 there are only two curves in every comparison: **semba-fdtd** and the **analytic MTL with the physical radius**
(r = 0.4064 mm, no fitted r_eff). It is lossless, in a homogeneous medium, exact in frequency (chain matrix) and brought to time by
FFT. The thin-wire effect of the solver (about +6 % in Zin here) is therefore part of the difference that is read, not corrected.

- **Riser inductance** `L = mu0 h / (2 pi) (ln(2h/r) - 1)` = 14.4 nH per terminal, from the formula with the physical radius, not
  fitted. The risers are in the FDTD model (20 mm of wire at each end) and not in the book's ideal line, so they are part of the
  analytic reference.
- **Paul's own circuit** (nominal radius, ideal terminals, no risers) is used only by `book_check`, which proves that the analytic
  code reproduces the book (section 5). Its plateaus (+23.3 / -32.0 mV) are printed as INFO next to the comparison.

## 5. Checks and thresholds

`FAIL` blocks the case; `WARN` is reported but not fatal; `INFO` is for reading.

Input (`paul_d28_input.py`): grid lists match `numberOfCells`; adjacent cell ratio at most 1.3; polylines are base-near /
top-near / top-far / base-far; both wires have the same extent and height; lossless wire of equal radius; r/dy at most 0.11;
four pure 50 ohm terminals; PEC plane covers the whole footprint at k = 0 and all four ends sit on it; margin to the
absorbing faces at least 4 h (WARN); lower z face PEC, the other five Mur or PML; generator is a voltage source at the
generator-wire near base; four wire-current probes mapped to roles; excitation is the book's PULSE (12.5 / 7.5 / 12.5 ns, 1 V,
uniform axis); geometry equals the book; WARN if semba-fdtd will correct the time step (the exact dt, steps and window are printed);
window 200 ns covered by the `.exc`.

Reference (`book_check`): L and C equal `SPICEMTL_D28.OUT` to 5 digits; modal Z0 (323.42 / 226.92 ohm) and delay equal the
book's subcircuit; `|V_NE / V_S node|` at 10 kHz is -66.2 dB (Fig. D.30); the frequency-domain solver agrees with an
independent time-domain (modal bounce) solution within 0.5 % RMS.

Generator wire (`paul_d28_calibration.py`), first-pass windows only:

| Check | Threshold |
|---|---|
| Near-end 50 % edges against the source | within 0.15 ns (the riser adds about 0.07 ns); WARN |
| Delay far - near (both edges) equals L/c | within 1 % |
| Probe sign | positive near -> far |
| Zin = V_S / I - R_S on the plateau against the analytic one | INFO, FAIL above 15 % (gross-error band) |
| V_S / I - R_S flat on the plateau | drift below 1 % (WARN) |

`Zin = Zc11 - Zc12^2 / (Zc22 + R_NE)`: the receptor wire, loaded by R_NE, lowers the input impedance (285.2 ohm; Zc11 alone
would be 292.0 ohm).

Cross-talk and comparison (`paul_d28_crosstalk.py`, `paul_d28_analytic.py`):

| Check | Threshold |
|---|---|
| NE first plateau positive, FE negative | FAIL |
| NE maximum and FE minimum against the analytic MTL | INFO; FAIL above 25 % (gross-error band) |
| First plateaus and the book's plateaus | INFO |
| Cross-correlation lag of NE, FE | INFO; FAIL above 0.5 ns |
| Generator-wire currents, RMS of the own peak | WARN above 5 %; FAIL above 15 % |
| NE and FE waveforms, RMS of the own peak | FAIL above 30 % |
| `|H_NE|`, `|H_FE|` against the MTL cut at the same instant, 3 to 100 MHz | WARN if the maximum exceeds 3 dB; FAIL if the RMS exceeds 3 dB; bins within 4 MHz of n c / (2 L) (32, 64, 96 MHz) skipped |
| No late growth | FAIL |
| Tail after 150 ns against the analytic tail | INFO; FAIL above 30 % RMS |

The differences to the analytic line are the result (INFO lines); only gross errors fail, as in c2 and c3. The gross band of the
transfer function is on the RMS because a narrow notch of NE (near 45 MHz) moves by a fraction of a MHz with the thin-wire L' and C'
and gives a large maximum in a few bins.

### 5.1 Figures

Two figures with two vertical panels each, the style of c1, c2 and c3: semba-fdtd solid (near / NE `C0`, far / FE `C1`), analytic MTL
dotted (near / NE black, far / FE gray), 200 ns axis, legends in every panel.

| File | Upper panel | Lower panel |
|---|---|---|
| `paul_d28_time.png` | generator-wire currents (mA), near and far | NE and FE voltages (mV) |
| `paul_d28_db.png` | transfer function `|V / V_S|` (dB), analytic cut at the same 200 ns record | ring-down of the four currents re their own peak (dB), `C0` to `C3` |

**Why the transfer function is compared on the same record.** The book's 200 ns window ends while the mismatched line
(Gamma_L about -0.70) is still ringing: the NE voltage is at -14 dB of its peak. The FDTD spectrum is that of the truncated
record, so the MTL time response is cut at the same instant and divided by the same source spectrum. The infinite-record MTL and
Paul Fig. D.30 (relative to the line-input node) are no longer drawn; the -66.2 dB at 10 kHz is checked in `book_check`. The trapezoid has spectral nulls at
multiples of 50 and 80 MHz, so the band where the source is above -40 dB is only 3.8-48.8, 51.6-76.0 and 86.4-92.0 MHz.

**For a longer record:** `python paul_d28_make_exc.py --window 500e-9`, set the Solver final time to 5e-7 s and the file in the
generator's Magnitude. About 5 minutes. The NE voltage then rings down below -40 dB and the transfer function can be compared with
the infinite-record MTL.

Solver report (`paul_d28_solver_report.py`): energy lower at the end than at the first report (no 60 dB criterion on a record that
ends mid-ringing); speed above 20 Mcells/s (small grids run slower than the 120 Mcells/s of case B); no solver warning other than the
benign `create_symlink`.

## 6. Self-test (`paul_d28_selftest.py`)

16 tests, no solver: the `.exc` writer reproduces the delivered file; the delivered JSON passes with only the time-step WARN; the
reference matches the book; synthetic data (the analytic MTL with 0.3 % noise) gives 0 FAIL and 0 WARN; a flipped current, a
35 % wrong victim amplitude, a 25 % wrong generator-wire current and a 0.5 ns shift are caught; and eight tampered
copies of the JSON (75 ohm terminal, PEC upper face, missing probe, 600 steps, wire moved up, 10 mm cell breaking the grading,
Mur lower face, wrong radius) plus a trapezoid with a 20 ns flat top are caught.

## 7. Result of the real run (17/11/2026, 1.5 min, 24602 steps, 77 Mcells/s, solver git cd069a61)

Analysed from the raw files with this pipeline: **51 passed, 3 warnings, 0 failed.** The warnings are the solver's time-step
correction, the `create_symlink` message in `Warnings.txt`, and the maximum of `|H_NE|` (8.3 dB in one bin at 45.1 MHz, a narrow
notch; the RMS over the band is 1.4 dB).

| Quantity | semba-fdtd | Analytic MTL, physical radius + risers | Difference |
|---|---|---|---|
| NE maximum | +21.23 mV | +23.40 mV | -9.3 % |
| FE minimum | -29.90 mV | -32.09 mV | -6.8 % |
| NE / FE first plateau | +21.22 / -29.77 mV | +23.32 / -31.98 mV | -9.0 % / -6.9 % |
| Zin of the generator wire | 285.0 ohm | 268.0 ohm | +6.3 % |
| Delay, generator wire | 15.626 ns (+0.22 % over L/c) | 15.591 ns | +35 ps |
| RMS, generator wire near / far | 1.80 % / 1.29 % of the own peak | | |
| RMS, NE / FE | 3.89 % / 2.88 % of the own peak | | |
| Lag, NE / FE | 0 / -28 ps | | |
| `|H_NE|` (same 200 ns record, 3 to 100 MHz) | mean -0.80 dB, rms 1.43 dB, max 8.27 dB (45.1 MHz) | | |
| `|H_FE|` (same record) | mean -0.77 dB, rms 0.80 dB, max 1.33 dB (91.0 MHz) | | |
| Tail after 150 ns | RMS 0.46 % of the own peak | | |

What the numbers say:

- The deficit of about -9 % in NE and -7 % in FE (and +6 % in Zin) is the thin-wire effect of the solver, the same one seen in
  c1, c2 and c3: the radius that gives the measured Zin is 0.758 r. It is **not discretisation**; the first tutorial reading
  (four cells across h and s) was wrong. The deficit is smaller in FE than in NE, as an increase of L' and a decrease of C' predicts.
- The risers are in the model: the near-end 50 % crossings are 59 ps after the source, close to the 67 ps the riser takes at c, and
  the formula inductance (14.4 nH per terminal) is part of the analytic reference.
- The tail after 150 ns equals the analytic tail to 0.46 %: the ringing is physical.
- The reference reproduces the book (`book_check`): L and C to 5 digits, Z0 = 323.42 / 226.92 ohm, T = 15.5908 ns, and -66.22 dB
  at 10 kHz (Fig. D.30: -66.2 dB). The book's plateaus (+23.33 / -31.99 mV) equal the analytic ones to 0.1 %.

## 8. Where the first tutorial is out of date

`claude/tutorial_paul_D28_crosstalk_EN.md` still describes the first attempt. Items to correct:

| Tutorial | Now |
|---|---|
| Wires flavor HOLLAND, MTLN off (section 4, step 10) | This build has only MTLN wires; the effective radius from Zin is about 0.758 r. |
| Boundaries Mur, margin about 10 h (section 4, step 12) | The run uses PML on five faces, margin 4 to 5 h. |
| Grid options A (813 x 80 x 40) and B (813 x 66 x 37) | The run used a graded 247 x 30 x 15 (6 mm to 24 mm along the line). |
| Step 10: leave the time step empty | The JSON holds 1.5407e-10 s and the solver corrects it; set 8.128e-12 s and 24606 steps (200.0 ns; the check prints the numbers). |
| Probes at Vertex1 / Vertex4 (z = 0) | The probes sit at the tops of the risers (z = 20 mm). |
| Section 7.1: the -10 % plateau points to under-resolved mutual coupling | It is the thin-wire effective radius; refining does not remove it. |
| Section 7.2: run 2 pending, decision rule | Closed by the run of 12/11 (section 7 above). |

## 9. Notes and pitfalls

- A new run overwrites the `.dat` files. Copy the folder first to keep the old one; `paul_d28_results.npz` holds the numbers of the
  last analysed run.
- `Report.txt` prints the 12/11 run's `Total Mcells` = 0.278, more than 247 x 30 x 15 = 0.111 because of the PML layers; the run
  plan uses the number of an earlier Report when it exists.
- The `create_symlink` warning in `Warnings.txt` is harmless when source and target are the same file in the same folder.
- A flat top of 20 ns is the 50 % width of the pulse (12.5/2 + 7.5 + 12.5/2), not the flat top; the book's card gives 7.5 ns.
