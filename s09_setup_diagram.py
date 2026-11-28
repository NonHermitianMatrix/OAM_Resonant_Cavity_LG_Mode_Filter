#!/usr/bin/env python
"""
s09_setup_diagram.py -- one figure that explains the whole l-sign filter setup.
Top: the setup (not to scale; real distances written on it), numbered checkpoints, the physics,
     and the main numbers (from outputs/ring/*.json).
Bottom: intensity and phase of the beam at every checkpoint (from the s07 monitors).
Output: outputs/figs/s09_setup_diagram.png
"""
import json
import math
import os

import numpy as np

import ls_common as S
import oam_common as C

S.ensure_dirs()
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Polygon

D = json.load(open(S.RING_JSON)) if os.path.exists(S.RING_JSON) else {}
RJ = os.path.join(S.D_RING, "results.json")
R = json.load(open(RJ)) if os.path.exists(RJ) else {}

fig = plt.figure(figsize=(19, 13.5))
ax = fig.add_axes([0.01, 0.30, 0.98, 0.64])
ax.set_xlim(0, 158)
ax.set_ylim(0, 80)
ax.set_aspect("equal")
ax.axis("off")
CA, CB, CM = "#1f5aa6", "#c0392b", "#7d3c98"


def beam(p, q, c, lw=3.0, arrow=True, ls="-"):
    ax.plot([p[0], q[0]], [p[1], q[1]], color=c, lw=lw, ls=ls, solid_capstyle="round", zorder=2)
    if arrow:
        m = (0.55 * p[0] + 0.45 * q[0], 0.55 * p[1] + 0.45 * q[1])
        d = (q[0] - p[0], q[1] - p[1])
        n = math.hypot(*d)
        ax.annotate("", xy=(m[0] + 0.01 * d[0] / n, m[1] + 0.01 * d[1] / n), xytext=m,
                    arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, mutation_scale=18), zorder=3)


def mirror(c, direction, curved=False, inward=(0, 0), half=3.2, color="0.25", label=None, loff=(0, 0)):
    dx, dy = direction
    n = math.hypot(dx, dy)
    dx, dy = dx / n, dy / n
    s = np.linspace(-1, 1, 30)
    off = (0.9 * (1 - s ** 2)) if curved else 0 * s
    ix, iy = inward
    ni = math.hypot(ix, iy) or 1
    x = c[0] + s * half * dx - off * ix / ni
    y = c[1] + s * half * dy - off * iy / ni
    ax.plot(x, y, color=color, lw=6, solid_capstyle="butt", zorder=4)
    if label:
        ax.text(c[0] + loff[0], c[1] + loff[1], label, fontsize=10, ha="center", va="center", zorder=5)


def spp(c, l, color):
    ax.add_patch(Circle(c, 3.0, fc="#dfe9f5", ec=color, lw=2, zorder=4))
    t = np.linspace(0, 2 * np.pi * 0.95, 200)
    r = 0.4 + 2.2 * t / (2 * np.pi)
    sgn = 1 if l > 0 else -1
    ax.plot(c[0] + r * np.cos(sgn * t), c[1] + r * np.sin(sgn * t), color=color, lw=1.5, zorder=5)
    ax.annotate("", xy=(c[0] + 2.6 * math.cos(sgn * 0.3), c[1] + 2.6 * math.sin(sgn * 0.3)),
                xytext=(c[0] + 2.6, c[1] - 0.01 * sgn), arrowprops=dict(arrowstyle="->", color=color, lw=1.4), zorder=5)
    ax.text(c[0], c[1] - 4.6, f"SPP l = {l:+d}\n(HDPE staircase,\n{18*abs(l)} steps)", fontsize=8.5, ha="center", va="top")


def dove(c, label=None):
    w, h = 4.2, 1.6
    ax.add_patch(Polygon([[c[0] - w, c[1] - h], [c[0] + w, c[1] - h], [c[0] + w - 1.6, c[1] + h],
                          [c[0] - w + 1.6, c[1] + h]], closed=True, fc="#cfe8d8", ec="#2e7d4f", lw=1.6, zorder=4))
    if label:
        ax.text(c[0], c[1] - 3.3, label, fontsize=8, ha="center", va="top", color="#2e7d4f")


def mark(c, k):
    ax.add_patch(Circle(c, 1.55, fc="#ffd54f", ec="k", lw=1, zorder=6))
    ax.text(c[0], c[1], str(k), fontsize=9, ha="center", va="center", weight="bold", zorder=7)


# ---- positions (schematic)
SA, SB = (6, 30), (6, 12)
PA, PB = (24, 30), (24, 12)
BS, FM = (46, 30), (46, 12)
M1, M2, M3, M4 = (46, 52), (46, 72), (88, 72), (88, 52)
P1, P2 = (60, 52), (73, 52)
T_out, R_out = (88, 30), (26, 52)

for c, txt, col in ((SA, "source A\n276 GHz, 1 W\nGaussian", CA), (SB, "source B\n276 GHz, 1 W\nGaussian", CB)):
    ax.add_patch(FancyBboxPatch((c[0] - 5, c[1] - 3), 8, 6, boxstyle="round,pad=0.3", fc="white", ec=col, lw=2, zorder=4))
    ax.text(c[0] - 1, c[1], txt, fontsize=8.5, ha="center", va="center", zorder=5)
beam((SA[0] + 3, SA[1]), PA, CA)
beam((SB[0] + 3, SB[1]), PB, CB)
spp(PA, S.L_A, CA)
spp(PB, S.L_B, CB)
beam((PA[0] + 3, PA[1]), BS, CA)
beam((PB[0] + 3, PB[1]), FM, CB)
mirror(FM, (1, 1), label="fold\nmirror", loff=(5, -2.5))
beam(FM, BS, CB)
ax.add_patch(Polygon([[BS[0] - 2.2, BS[1]], [BS[0], BS[1] + 2.2], [BS[0] + 2.2, BS[1]], [BS[0], BS[1] - 2.2]],
                     closed=True, fc="#eeeeee", ec="0.3", lw=1.4, zorder=4))
ax.plot([BS[0] - 1.6, BS[0] + 1.6], [BS[1] - 1.6, BS[1] + 1.6], color="0.3", lw=1.4, zorder=5)
ax.text(BS[0] - 4.2, BS[1] - 3.6, "50/50 beam\nsplitter", fontsize=8.5, ha="center", va="top")
beam(BS, (BS[0] + 14, BS[1]), "0.55", lw=2, ls="--")
ax.text(BS[0] + 15, BS[1] + 1.2, "other 50 %\n(not used)", fontsize=8, color="0.45", va="bottom")
beam(BS, M1, CM, lw=3.5)
zp = D.get("Z_prop_mm", S.Z_PROP)
ax.text(M1[0] - 1.5, 0.5 * (BS[1] + M1[1]), f"merged beam\n(l = +1 and -1)\nfree space\n{S.Z_PROP_LAM:g} lambda\n= {zp:.0f} mm",
        fontsize=8.5, ha="right", va="center", color=CM)

# ring: M1 -> M2 -> M3 -> M4 -> prisms -> M1
beam(M1, M2, CA, lw=3.5)
beam(M2, M3, CA, lw=3.5)
beam(M3, M4, CA, lw=3.5)
beam(M4, P2, CA, lw=3.5)
beam(P2, P1, CA, lw=3.5, arrow=False)
beam(P1, M1, CA, lw=3.5)
mirror(M1, (1, -1), label="M1  input\n(flat Si Bragg mirror)", loff=(-8.5, -4.5))
mirror(M2, (1, 1), curved=True, inward=(1, -1), color="#1f3a6b",
       label=f"M2 curved\nR = {D.get('Rc_mm', float('nan')):.0f} mm", loff=(-8, 2.5))
mirror(M3, (1, -1), curved=True, inward=(-1, -1), color="#1f3a6b",
       label=f"M3 curved\nR = {D.get('Rc_mm', float('nan')):.0f} mm", loff=(8.5, 2.5))
mirror(M4, (1, 1), label="M4  output\n(flat Si Bragg mirror)", loff=(9.5, 2.0))
dove(P1)
dove(P2)
ax.text(0.5 * (P1[0] + P2[0]), P1[1] - 3.3, f"two Dove prisms, turned {S.ROT_DEG/2:g} deg to each other:\n"
        f"the picture is rotated {S.ROT_DEG:g} deg every lap", fontsize=8.5, ha="center", va="top", color="#2e7d4f")
if D:
    ax.text(0.5 * (M2[0] + M3[0]), M2[1] + 2.4, f"{D['a_mm']:.0f} mm", fontsize=8.5, ha="center")
    ax.text(M1[0] + 1.3, 0.5 * (M1[1] + M2[1]), f"{D['s1_mm']:.0f} mm", fontsize=8.5, ha="left")
    ax.text(M3[0] - 1.3, 0.5 * (M3[1] + M4[1]), f"{D['s1_mm']:.0f} mm", fontsize=8.5, ha="right")
    ax.text(0.5 * (M1[0] + P1[0]), M1[1] + 1.4, f"{D['Z_prop_mm']:.0f} mm", fontsize=8.5, ha="center")
    ax.text(0.5 * (P2[0] + M4[0]), M4[1] + 1.4, f"{D['Z_prop_mm']:.0f} mm", fontsize=8.5, ha="center")
ax.text(67, 64, "ring cavity\n(light goes round\nclockwise here)", fontsize=10, ha="center", va="center", color=CA)
beam(M4, T_out, CA, lw=3.5)
ax.add_patch(FancyBboxPatch((T_out[0] - 4, T_out[1] - 4.5), 8, 3, boxstyle="round,pad=0.2", fc="white", ec=CA, lw=2))
ax.text(T_out[0], T_out[1] - 3, "detector", fontsize=8.5, ha="center", va="center")
ax.text(T_out[0] + 3, 0.5 * (M4[1] + T_out[1]), "transmitted:\nonly l = +1", fontsize=10, color=CA, va="center")
beam(M1, R_out, CB, lw=3.5)
ax.text(R_out[0] - 0.5, R_out[1] + 1.5, "reflected:\nthe l = -1 light", fontsize=10, color=CB, ha="center", va="bottom")

# checkpoints
for c, k in (((SA[0] + 6, SA[1] + 3), 1), ((SB[0] + 6, SB[1] + 3), 1), ((PA[0] + 6, PA[1] + 3), 2),
             ((PB[0] + 6, PB[1] + 3), 2), ((BS[0] + 2.2, BS[1] + 6), 3), ((M1[0] + 2.2, M1[1] - 5.5), 4),
             ((M1[0] + 3, M1[1] + 5), 5), ((0.5 * (P1[0] + P2[0]), P1[1] + 3.5), 6),
             ((M4[0] - 2.5, M4[1] - 7), 7), ((M1[0] - 7, M1[1] + 2.2), 8)):
    mark(c, k)

# physics and numbers
phys = ("How it works\n"
        "1. rotating the picture by " + r"$\alpha$" + " multiplies " + r"$e^{il\theta}$" + " by " + r"$e^{-il\alpha}$" + "\n"
        "2. resonance, per lap:  " + r"$kL - (2p+|l|+1)\,\psi - l\,\alpha = 2\pi q$" + "\n"
        f"3. " + r"$\alpha$" + f" = {S.ROT_DEG:g} deg:  l = +1 and l = -1 differ by 2" + r"$\alpha$" + f" = {2*S.ROT_DEG:g} deg\n"
        "4. the length is set for l = +1: it builds up and passes;\n"
        "    l = -1 is off resonance and is reflected at M1")
ax.text(103, 33, phys, fontsize=10.5, va="top", ha="left", linespacing=1.6,
        bbox=dict(boxstyle="round,pad=0.6", fc="#fff8e1", ec="#c9a227"))
if D:
    nums = (f"design (s06)\n"
            f"lambda = {S.LAM:.3f} mm, beam waist {S.W0_MM:.2f} mm\n"
            f"cavity mode waist {D['w_b_mm']:.2f} mm (at the prisms)\n"
            f"lap L = {D['L_lap_mm']:.0f} mm, Gouy psi = {D['psi']/math.pi:.3f} pi\n"
            f"finesse {D['finesse']:.0f}, FSR {1e3*D['fsr_ghz']:.0f} MHz,\n"
            f"line width {D['linewidth_mhz']:.1f} MHz")
    if R:
        nums += (f"\n\nresult (s07)\n"
                 f"T(l = +1) = {R['T_target']:.3f}\n"
                 f"T(l = -1) = {R['T_other_sign']:.1e}  ({R['extinction_dB']:.0f} dB)\n"
                 f"output {100*R['purity_T']:.1f} % l = +1")
    ax.text(103, 79, nums, fontsize=10, va="top", ha="left", family="monospace",
            bbox=dict(boxstyle="round,pad=0.5", fc="#eef3fb", ec=CA))
fig.text(0.5, 0.985, f"l-sign filter at {S.F0:g} GHz: two beams with l = +1 and l = -1 are merged; a ring cavity with an "
         f"image rotator passes only l = +1", fontsize=15, weight="bold", va="top", ha="center")
ax.text(0.5, 79, "not to scale (real distances are written on it)\nyellow circles = checkpoints, pictures below",
        fontsize=9.5, va="top", color="0.35")

# ---- checkpoint pictures
MON = [("in_A", "1  beam A"), ("in_B", "1  beam B"), ("spp_A", "2  after SPP +1"), ("spp_B", "2  after SPP -1"),
       ("merged", "3  merged"), ("ring_input", "4  at M1 (input)"), ("intracavity", "5  inside, at M1"),
       ("prisms", "6  at the prisms"), ("transmitted", "7  transmitted"), ("reflected", "8  reflected")]
for j, (m, lab) in enumerate(MON):
    a1 = fig.add_axes([0.025 + j * 0.0975, 0.155, 0.09, 0.13])
    a2 = fig.add_axes([0.025 + j * 0.0975, 0.015, 0.09, 0.13])
    for a in (a1, a2):
        a.set_xticks([]); a.set_yticks([])
    a1.set_title(lab, fontsize=8.5)
    if not os.path.exists(os.path.join(C.D_FIELDS, f"mon_{m}.npz")):
        a1.text(0.5, 0.5, "run s07", ha="center", va="center", transform=a1.transAxes, fontsize=8)
        continue
    E, _, x, meta = C.load_monitor(m)
    I = np.abs(E) ** 2
    w = S.second_moment_radius(E, x)
    h = min(abs(x[0]), max(3.0 * w, 4 * S.LAM))
    sl = np.abs(x) <= h
    E, I, xs = E[np.ix_(sl, sl)], I[np.ix_(sl, sl)], x[sl]
    ext = [xs[0], xs[-1], xs[0], xs[-1]]
    a1.imshow(I.T / max(I.max(), 1e-300), origin="lower", extent=ext, cmap="inferno")
    Rc = meta.get("Rc_mm", math.inf)
    if Rc is not None and np.isfinite(Rc):
        X, Y = np.meshgrid(xs, xs, indexing="ij")
        E = E * np.exp(-1j * S.K0 * (X ** 2 + Y ** 2) / (2 * Rc))
    a2.imshow(np.ma.masked_where(I < 1e-3 * I.max(), np.angle(E)).T, origin="lower", extent=ext,
              cmap="twilight", vmin=-np.pi, vmax=np.pi)
    P = C.power_W([E], float(x[1] - x[0]))
    a2.set_xlabel(f"{P:.3g} W, +-{h:.0f} mm", fontsize=7.5)
fig.text(0.008, 0.22, "intensity", rotation=90, fontsize=10, va="center")
fig.text(0.008, 0.08, "phase (colour = angle)", rotation=90, fontsize=10, va="center")
out = os.path.join(C.D_FIGS, "s09_setup_diagram.png")
plt.savefig(out, dpi=110)
print(f"   wrote {out}")
