#!/usr/bin/env python
"""
s08_figures.py -- plots and table of the l-sign filter (reads s06, s07).

  s08_intensity.png     intensity |E|^2 at every checkpoint
  s08_phase.png         phase at every checkpoint (wavefront curvature removed)
  s08_l_spectra.png     share of each l at every checkpoint
  s08_power.png         power at every checkpoint
  s08_beam_width.png    beam radius along the path (design) and measured at the checkpoints
  s08_cavity_scan.png   power out of the ring vs cavity length: l = +1 and l = -1 peaks
  outputs/summary.txt   the same numbers as a table
"""
import json
import math
import os

import numpy as np

import ls_common as S
import oam_common as C

S.ensure_dirs()
C.clean_figs("s08")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C.banner("s08  figures: intensity, phase, l, power and width at the checkpoints; cavity scan")
Dz = json.load(open(S.RING_JSON))
R = json.load(open(os.path.join(S.D_RING, "results.json")))
MON = ["in_A", "in_B", "spp_A", "spp_B", "merged", "ring_input", "intracavity", "prisms", "transmitted", "reflected"]
TITLE = {"in_A": "beam A (Gaussian)", "in_B": "beam B (Gaussian)", "spp_A": f"after SPP l = {S.L_A:+d}",
         "spp_B": f"after SPP l = {S.L_B:+d}", "merged": "merged (beam splitter)",
         "ring_input": f"at M1, {S.Z_PROP_LAM:g} lambda later", "intracavity": "inside the ring (at M1)",
         "prisms": "inside the ring (at the prisms)", "transmitted": "transmitted (out of M4)",
         "reflected": "reflected (back from M1)"}
P_input = 2 * S.P_BEAM_W
data = {}
for m in MON:
    Ex, _, x, meta = C.load_monitor(m)
    sp = C.oam_spectrum([Ex], x, r_max=0.95 * x[-1], lmin=-S.LMAX_SPEC, lmax=S.LMAX_SPEC)
    data[m] = dict(E=Ex, x=x, meta=meta, P=C.power_W([Ex], float(x[1] - x[0])), sp=sp,
                   w=S.second_moment_radius(Ex, x))

# ----------------------------------------------------------------------------- 1, 2 intensity and phase
for kind in ("intensity", "phase"):
    fig, ax = plt.subplots(2, 5, figsize=(19, 8.2))
    for a, m in zip(ax.ravel(), MON):
        d = data[m]
        E, x = d["E"], d["x"]
        h = min(abs(x[0]), max(3.0 * d["w"], 4 * S.LAM))
        sl = np.abs(x) <= h
        Es = E[np.ix_(sl, sl)]
        xs = x[sl]
        I = np.abs(Es) ** 2
        ext = [xs[0], xs[-1], xs[0], xs[-1]]
        if kind == "intensity":
            a.imshow(I.T / max(I.max(), 1e-300), origin="lower", extent=ext, cmap="inferno")
            a.set_title(f"{TITLE[m]}\n{d['P']:.4g} W, radius {d['w']:.2f} mm", fontsize=9)
        else:
            Rc = d["meta"].get("Rc_mm", math.inf)
            X, Y = np.meshgrid(xs, xs, indexing="ij")
            if Rc is not None and np.isfinite(Rc):
                Es = Es * np.exp(-1j * S.K0 * (X ** 2 + Y ** 2) / (2 * Rc))
            ph = np.ma.masked_where(I < 1e-3 * I.max(), np.angle(Es))
            a.imshow(ph.T, origin="lower", extent=ext, cmap="twilight", vmin=-np.pi, vmax=np.pi)
            a.set_title(f"{TITLE[m]}\nmain l = {d['sp']['dominant']:+d}", fontsize=9)
        a.set_xlabel("x (mm)", fontsize=8)
        a.set_ylabel("y (mm)", fontsize=8)
        a.tick_params(labelsize=7)
    fig.suptitle(f"s08  {kind} at the checkpoints, {S.F0:g} GHz" +
                 (" (|E|^2, each normalized to its maximum)" if kind == "intensity" else
                  " (colour = phase from -pi to pi; wavefront curvature removed; the colour turns l times "
                  "around the centre)"), fontsize=11)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(os.path.join(C.D_FIGS, f"s08_{kind}.png"), dpi=100)
    plt.close(fig)

# ----------------------------------------------------------------------------- 3 l spectra
fig, ax = plt.subplots(2, 5, figsize=(19, 7.5), sharey=True)
for a, m in zip(ax.ravel(), MON):
    sp = data[m]["sp"]
    sel = np.abs(sp["l"]) <= 5
    fr = 100 * sp["frac"][sel]
    ls = sp["l"][sel]
    a.bar(ls, fr, color=["#1f5aa6" if l == S.L_T else "#c0392b" if l == -S.L_T else "0.6" for l in ls])
    for l, v in zip(ls, fr):
        if v >= 1:
            a.text(l, v + 2, f"{v:.1f}", ha="center", fontsize=7)
    a.set_title(TITLE[m], fontsize=9)
    a.set_xticks(range(-5, 6))
    a.set_xlabel("l", fontsize=8)
    a.set_ylim(0, 115)
for a in ax[:, 0]:
    a.set_ylabel("% of the power")
fig.suptitle(f"s08  share of each l at the checkpoints (blue l = {S.L_T:+d}, red l = {-S.L_T:+d})", fontsize=11)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(os.path.join(C.D_FIGS, "s08_l_spectra.png"), dpi=100)
plt.close(fig)

# ----------------------------------------------------------------------------- 4 power
fig, a = plt.subplots(figsize=(13, 5))
Ps = [data[m]["P"] for m in MON]
a.bar(range(len(MON)), Ps, color=["0.55"] * 2 + ["#2e7d4f"] * 3 + ["#1f5aa6"] * 3 + ["#1f5aa6", "#c0392b"])
for i, v in enumerate(Ps):
    a.text(i, v * 1.02, f"{v:.3g} W\n{100*v/P_input:.1f} %", ha="center", fontsize=8)
a.set_xticks(range(len(MON)))
a.set_xticklabels([TITLE[m] for m in MON], rotation=25, ha="right", fontsize=8)
a.set_ylabel("power (W)")
a.set_title(f"s08  power at the checkpoints (% of the two input beams, {P_input:g} W); inside the ring the "
            "power builds up", fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(C.D_FIGS, "s08_power.png"), dpi=105)
plt.close(fig)

# ----------------------------------------------------------------------------- 5 beam width
f, a_len, u, L = Dz["f_mm"], Dz["a_mm"], Dz["u_mm"], Dz["L_lap_mm"]
zq, qq = S.q_along_lap(f, a_len, u)
wl = np.array([S.w_of_q(q) for q in qq])
path = S.Z_PROP + (zq - S.Z_PROP) % L
o = np.argsort(path)
z_in = np.linspace(0, S.Z_PROP, 200)
w_in = np.array([S.w_of_q(complex(z, S.ZR_B)) for z in z_in])
fig, ax = plt.subplots(1, 2, figsize=(17, 5.5), gridspec_kw=dict(width_ratios=[1.6, 1]))
a = ax[0]
for fac, lab, ls_ in ((1.0, "LG(0,0) radius of the mode", "-"), (math.sqrt(2.0), "LG(0,1) radius = sqrt2 x", "--")):
    a.plot(z_in, fac * w_in, color="#2e7d4f", ls=ls_)
    a.plot(path[o], fac * wl[o], color="#1f5aa6", ls=ls_, label=lab)
pos = Dz["positions_mm"]
marks = [(0, "SPPs, splitter"), (S.Z_PROP, "M1")] + \
        [(S.Z_PROP + (pos[k] - S.Z_PROP) % L, k) for k in ("M2", "M3", "M4")] + [(L, "prisms"), (S.Z_PROP + L, "M1")]
for xm, lab in marks:
    a.axvline(xm, color="0.65", lw=0.8)
    a.text(xm, 0.2, " " + lab, rotation=90, fontsize=8, va="bottom")
for m in MON:
    a.plot(data[m]["meta"]["z_mm"], data[m]["w"], "o", ms=6, mfc="none", color="k")
a.plot([], [], "o", mfc="none", color="k", label="measured at the checkpoints (second moment)")
a.set_xlabel("distance along the beam (mm): 150 lambda of free space, then one lap of the ring")
a.set_ylabel("beam radius (mm)")
a.set_title("beam radius along the path", fontsize=10)
a.legend(frameon=False, fontsize=8)
a = ax[1]
a.barh(range(len(MON)), [data[m]["w"] for m in MON], color="#1f5aa6")
for i, m in enumerate(MON):
    a.text(data[m]["w"] * 1.01, i, f"{data[m]['w']:.2f} mm", va="center", fontsize=8)
a.set_yticks(range(len(MON)))
a.set_yticklabels([TITLE[m] for m in MON], fontsize=8)
a.invert_yaxis()
a.set_xlabel("beam radius sqrt(2 <r^2>) (mm)")
a.set_title("measured radius at each checkpoint", fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(C.D_FIGS, "s08_beam_width.png"), dpi=105)
plt.close(fig)

# ----------------------------------------------------------------------------- 6 cavity scan
sc = np.load(os.path.join(S.D_RING, "scan.npz"))
dL, P, Ls = sc["dL_um"], sc["P"], sc["l"]
o = np.argsort(dL)
fig, ax = plt.subplots(1, 2, figsize=(17, 5.2), gridspec_kw=dict(width_ratios=[1.6, 1]))
for a, zoom in zip(ax, (False, True)):
    tot = P.sum(axis=1)
    sel = np.ones_like(dL, bool) if not zoom else np.abs(dL - float(sc["dL_star_um"])) <= 6 * Dz["linewidth_mhz"] \
        / (Dz["fsr_ghz"] * 1e3) * S.LAM * 1e3
    plot = a.semilogy if not zoom else a.plot
    plot(dL[o][sel[o]], tot[o][sel[o]], color="k", lw=1.2, label="all")
    for l, c in ((S.L_T, "#1f5aa6"), (-S.L_T, "#c0392b")):
        plot(dL[o][sel[o]], P[o][:, Ls == l][:, 0][sel[o]], color=c, lw=1.4, label=f"l = {l:+d}")
    oth = tot - P[:, Ls == S.L_T][:, 0] - P[:, Ls == -S.L_T][:, 0]
    plot(dL[o][sel[o]], oth[o][sel[o]], color="0.6", lw=1, label="other l")
    a.axvline(float(sc["dL_star_um"]), color="#1f5aa6", ls="--", lw=0.9)
    a.set_xlabel("change of the lap length (um)" + ("" if zoom else "  -  one free spectral range = lambda"))
    a.set_ylabel("power out of the ring (W)")
    if not zoom:
        a.set_ylim(max(tot.max() * 1e-7, 1e-12), tot.max() * 3)
a = ax[0]
a.set_title(f"s08  cavity length scan at {S.F0:g} GHz: l = {S.L_T:+d} and l = {-S.L_T:+d} resonate "
            f"lambda x {S.ROT_DEG/180:.2f} apart (dashed: operating point)", fontsize=10)
a.legend(frameon=False, fontsize=8)
ax[1].set_title(f"zoom on the operating point: T(l = {S.L_T:+d}) = {R['T_target']:.3f}, "
                f"T(l = {-S.L_T:+d}) = {R['T_other_sign']:.1e}", fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(C.D_FIGS, "s08_cavity_scan.png"), dpi=105)
plt.close(fig)

# ----------------------------------------------------------------------------- table
rows = [f"l-sign filter at {S.F0:g} GHz: beams l = {S.L_A:+d} and {S.L_B:+d} ({S.P_BEAM_W:g} W each), merged, "
        f"{S.Z_PROP_LAM:g} lambda, ring cavity with {S.ROT_DEG:g} deg image rotation passing l = {S.L_T:+d}",
        f"ring: lap {Dz['L_lap_mm']:.1f} mm, curved mirrors R = {Dz['Rc_mm']:.1f} mm, finesse {Dz['finesse']:.1f}, "
        f"FSR {1e3*Dz['fsr_ghz']:.1f} MHz, linewidth {Dz['linewidth_mhz']:.2f} MHz", "",
        f"{'checkpoint':34s} {'power (W)':>10s} {'% of input':>10s} {'l=' + format(S.L_T, '+d') + ' %':>9s} "
        f"{'l=' + format(-S.L_T, '+d') + ' %':>9s} {'main l':>7s} {'radius (mm)':>11s}"]
for m in MON:
    d = data[m]
    sp = d["sp"]
    rows.append(f"{TITLE[m]:34s} {d['P']:10.4g} {100*d['P']/P_input:10.2f} "
                f"{100*sp['frac'][sp['l'] == S.L_T][0]:9.2f} {100*sp['frac'][sp['l'] == -S.L_T][0]:9.2f} "
                f"{sp['dominant']:+7d} {d['w']:11.2f}")
rows += ["", f"transmission of l = {S.L_T:+d}: {R['T_target']:.4f};  of l = {-S.L_T:+d}: {R['T_other_sign']:.2e};  "
         f"rejection {R['extinction_dB']:.1f} dB",
         f"the transmitted beam is {100*R['purity_T']:.2f} % l = {S.L_T:+d}; the reflected beam carries the "
         f"l = {-S.L_T:+d} light"]
open(os.path.join(C.OUT, "summary.txt"), "w").write("\n".join(rows) + "\n")
print("\n".join("   " + r for r in rows))
print("\n   wrote outputs/figs/s08_*.png and outputs/summary.txt")
