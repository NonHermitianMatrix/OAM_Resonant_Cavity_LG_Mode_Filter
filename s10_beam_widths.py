#!/usr/bin/env python
"""
s10_beam_widths.py -- beam radius from the start of the beams to the end: beam A, beam B and the
merged beam. Radius = sqrt(2 <r^2>) (= w for a Gaussian, sqrt2 w for an l = +-1 ring), measured on
the s07 fields, carried along the path with the same propagation, apertures and mirrors as s07:
  a  SPPs -> M1 (150 lambda): beam A alone, beam B alone, merged beam
  b  inside the ring, one lap from M1: M1 -> M2 -> M3 -> M4 -> prisms -> M1
  c  transmitted, after M4      d  reflected, after M1   (Z_AFTER_LAM more, default 150)
Inside and after the ring: beam A's light = l > 0 part, beam B's light = l < 0 part.
Grey dashed: ring mode LG(0,+-1) of the design, sqrt2 w(z).
Output: outputs/figs/s10_beam_widths.png, outputs/beam_widths.txt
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
from matplotlib.patches import Patch

Dz = json.load(open(S.RING_JSON))
LAM, Z = S.LAM, S.Z_PROP
Z_AFTER = C.knob("Z_AFTER_LAM", 150.0, float) * LAM
s1, a_len, Rc, a_ap, L = Dz["s1_mm"], Dz["a_mm"], Dz["Rc_mm"], Dz["aperture_mm"], Dz["L_lap_mm"]
f = Rc / 2
STEP = 3.0
CA, CB, CM, CD = "#1f5aa6", "#c0392b", "#7d3c98", "0.55"
C.banner("s10  beam radius from the start of the beams to the end")

dx = C.DX_LAM * LAM
w_M1, _ = C.q_to_wR(complex(Z, S.ZR_B))
n = S.odd_fast(max(C.K_WIN * 2 * a_ap, 2 * 1.1 * C.lg_radius(0, 12, w_M1, 1e-6)) / dx)
G = C.Grid(n, dx)
AP = (G.R <= a_ap).astype(float)
PH = C.mirror_phase(G, Rc, inside=True)


def load(name):
    E, _, x, _ = C.load_monitor(name)
    i0 = int(round(x[0] / dx)) + n // 2
    if abs(float(x[1] - x[0]) - dx) < 1e-6 * dx and i0 >= 0 and i0 + len(x) <= n:
        out = np.zeros((n, n), complex)
        out[i0:i0 + len(x), i0:i0 + len(x)] = E
        return out
    return G.from_meep(E, x * 1e3, x * 1e3)


lall = np.rint(np.fft.fftfreq(C.NTH) * C.NTH).astype(int)
r_max = 0.86 * G.x[-1]
rr = (np.arange(int(r_max / dx)) + 0.5) * dx


def widths(E):
    c = C.azimuthal_coeffs(E, G.x[0], dx, rr, C.NTH)
    p = np.abs(c) ** 2 * rr[:, None]
    P, M = p.sum(0), (p * rr[:, None] ** 2).sum(0)
    out = {}
    for key, sel in (("all", np.ones_like(lall, bool)), ("A", lall > 0), ("B", lall < 0)):
        Ps = P[sel].sum()
        out[key] = math.sqrt(2 * M[sel].sum() / Ps) if Ps > 0 else float("nan")
        out["f" + key] = float(Ps / P.sum()) if P.sum() > 0 else 0.0
    return out


def along(E0, length, z0=0.0):
    zs = np.linspace(0.0, length, max(6, int(math.ceil(length / STEP)) + 1))
    return z0 + zs, [widths(G.prop(E0, z)) for z in zs]


def col(ws, key):
    return np.array([w[key] for w in ws])


def wq(q):
    return math.sqrt(2.0) * S.w_of_q(q)


EA, EB, EM = load("spp_A"), load("spp_B"), load("merged")
za, wa_A = along(EA, Z)
_, wa_B = along(EB, Z)
_, wa_M = along(EM, Z)
da = [wq(complex(z, S.ZR_B)) for z in za]
print(f"   a  SPPs -> M1: {len(za)} points")

EC = load("intracavity")
segs = (("M2", s1, lambda E: E * AP * PH), ("M3", a_len, lambda E: E * AP * PH), ("M4", s1, lambda E: E * AP),
        ("prisms", Z, lambda E: S.rotate(E, S.ROT_DEG, G)), ("M1", Z, lambda E: E * AP))
zb, wb, marks, db = [], [], [], []
E, z0, q = EC, 0.0, complex(Z, S.ZR_B)
for name, seg, after in segs:
    zs, ws = along(E, seg, z0)
    zb += list(zs)
    wb += ws
    db += [wq(q + (z - z0)) for z in zs]
    q = q + seg
    if name in ("M2", "M3"):
        q = 1.0 / (1.0 / q - 1.0 / f)
    E = after(G.prop(E, seg))
    z0 += seg
    marks.append((z0, name))
zb = np.array(zb)
print(f"   b  one lap of the ring: {len(zb)} points")

ET, ER = load("transmitted"), load("reflected")
zc, wc = along(ET, Z_AFTER)
dc = [wq(complex(-Z + z, S.ZR_B)) for z in zc]
zd, wd = along(ER, Z_AFTER)
dd = [wq(complex(Z + z, S.ZR_B)) for z in zd]
print(f"   c, d  after M4 and after M1: {len(zc)} + {len(zd)} points")

W = {m: widths(load(m)) for m in ("in_A", "in_B", "spp_A", "spp_B", "merged", "ring_input", "prisms")}
W["intracavity"], W["transmitted"], W["reflected"] = wb[0], wc[0], wd[0]
CP = [("1  start: beams A, B", W["in_A"]["all"], W["in_B"]["all"], None, 1.0, 1.0),
      ("2  after the SPPs", W["spp_A"]["all"], W["spp_B"]["all"], None, 1.0, 1.0),
      ("3  merged", wa_A[0]["all"], wa_B[0]["all"], W["merged"]["all"], 0.5, 0.5),
      ("4  at M1 (outside)", wa_A[-1]["all"], wa_B[-1]["all"], W["ring_input"]["all"], 0.5, 0.5)]
for lab, m in (("5  inside, at M1", "intracavity"), ("6  at the prisms", "prisms"),
               ("7  transmitted (at M4)", "transmitted"), ("8  reflected (at M1)", "reflected")):
    CP.append((lab, W[m]["A"], W[m]["B"], W[m]["all"], W[m]["fA"], W[m]["fB"]))

lines = ["beam radius sqrt(2 <r^2>) in mm  (= w for a Gaussian, sqrt2 w for an l = +-1 ring)",
         "after the merge, A = l > 0 part, B = l < 0 part; share = fraction of the beam's power",
         "", f"{'checkpoint':26s} {'beam A':>8s} {'beam B':>8s} {'whole':>8s} {'share A':>9s} {'share B':>9s}"]
for lab, a, b, w, fa, fb in CP:
    lines.append(f"{lab:26s} {a:8.2f} {b:8.2f} {'-' if w is None else f'{w:.2f}':>8s} "
                 f"{100*fa:8.3g}% {100*fb:8.3g}%")
lines += ["", f"along the path: from the SPPs to M1 the radius grows from {wa_M[0]['all']:.2f} to "
          f"{wa_M[-1]['all']:.2f} mm; inside the ring it is smallest at the prisms "
          f"({min(col(wb, 'all')):.2f} mm) and largest at M2/M3 ({max(col(wb, 'all')):.2f} mm)"]
open(os.path.join(C.OUT, "beam_widths.txt"), "w").write("\n".join(lines) + "\n")
print("\n".join("   " + s for s in lines))

fig = plt.figure(figsize=(19, 11.5))
gs = fig.add_gridspec(2, 4, height_ratios=[1.2, 1], width_ratios=[Z, L, Z_AFTER, Z_AFTER],
                      hspace=0.32, wspace=0.06, left=0.05, right=0.99, top=0.9, bottom=0.1)
axs = [fig.add_subplot(gs[0, 0])]
axs += [fig.add_subplot(gs[0, j], sharey=axs[0]) for j in (1, 2, 3)]
ymax = 1.12 * max(np.nanmax(col(w, "all")) for w in (wa_M, wb, wc, wd))


def parts(a, z, ws, d):
    a.plot(z, col(ws, "all"), color=CM, lw=2.6, label="whole beam")
    for key, c, ls, who in (("A", CA, "--", "A (l > 0)"), ("B", CB, ":", "B (l < 0)")):
        fsh = ws[0]["f" + key]
        if fsh > 1e-9:
            a.plot(z, col(ws, key), color=c, lw=2, ls=ls, label=f"beam {who}: {100*fsh:.3g} % of the power")
    a.plot(z, d, color=CD, lw=1.2, ls="--", label="ring mode LG(0,+-1), design")


a = axs[0]
a.plot(za, col(wa_A, "all"), color=CA, lw=2.6, label=f"beam A alone (l = {S.L_A:+d})")
a.plot(za, col(wa_B, "all"), color=CB, lw=2.2, ls="--", label=f"beam B alone (l = {S.L_B:+d})")
a.plot(za, col(wa_M, "all"), color=CM, lw=2.4, ls=":", label="merged beam")
a.plot(za, da, color=CD, lw=1.2, ls="--", label="ring mode LG(0,+-1), design")
a.text(0.97, 0.04, "A, B and the merged beam\nhave the same radius:\nA and B are mirror images\n(l = +1 and l = -1)",
       transform=a.transAxes, fontsize=8.5, color="0.3", ha="right")
a.set_title(f"a   from the SPPs to M1\n({S.Z_PROP_LAM:g} lambda of free space)", fontsize=10.5)
a.set_xlabel("distance from the SPPs (mm)")
a.set_ylabel("beam radius sqrt(2<r^2>) (mm)")
a.legend(frameon=False, fontsize=8, loc="upper left")

a = axs[1]
parts(a, zb, wb, db)
for zm, nm in marks:
    a.axvline(zm, color="0.75", lw=0.9)
    a.text(zm, ymax * 0.985, nm + " ", rotation=90, fontsize=8.5, ha="right", va="top", color="0.35")
a.set_title("b   inside the ring: one lap, starting just inside M1\n(the light that builds up; checkpoints 5 and 6)",
            fontsize=10.5)
a.set_xlabel("distance along the lap from M1 (mm)")
a.legend(frameon=False, fontsize=8, loc="lower left")

a = axs[2]
parts(a, zc, wc, dc)
a.set_title(f"c   transmitted, after M4\n(checkpoint 7, then {Z_AFTER/LAM:g} lambda more)", fontsize=10.5)
a.set_xlabel("distance after M4 (mm)")
a.legend(frameon=False, fontsize=7.5, loc="lower left")

a = axs[3]
parts(a, zd, wd, dd)
a.set_title(f"d   reflected, after M1\n(checkpoint 8, then {Z_AFTER/LAM:g} lambda more)", fontsize=10.5)
a.set_xlabel("distance after M1 (mm)")
a.legend(frameon=False, fontsize=7.5, loc="lower right")
for a in axs:
    a.set_ylim(0, ymax)
    a.grid(alpha=0.25)
for a in axs[1:]:
    plt.setp(a.get_yticklabels(), visible=False)

a = fig.add_subplot(gs[1, :])
bw = 0.27
for i, (lab, wA, wB, wW, fA, fB) in enumerate(CP):
    for off, w, fsh, c in ((-bw, wA, fA, CA), (0.0, wB, fB, CB), (bw, wW, None, CM)):
        if w is None or not np.isfinite(w) or (fsh is not None and fsh < 1e-9):
            continue
        a.bar(i + off, w, bw * 0.92, color=c, alpha=0.9 if (fsh is None or fsh >= 0.01) else 0.35)
        t = f"{w:.1f}" + ("" if fsh is None or fsh >= 0.01 else f"\n({100*fsh:.2g} %)")
        a.text(i + off, w + 0.3, t, ha="center", va="bottom", fontsize=7.5)
hd = [Patch(color=CA, label="beam A (after the merge: the l > 0 part)"),
      Patch(color=CB, label="beam B (after the merge: the l < 0 part)"),
      Patch(color=CM, label="whole beam"),
      Patch(color="0.6", alpha=0.35, label="pale: less than 1 % of the power (share in brackets)")]
a.set_xticks(np.arange(len(CP)))
a.set_xticklabels([c[0] for c in CP], fontsize=9)
a.set_ylabel("beam radius (mm)")
a.set_ylim(0, 1.3 * max(max(v for v in c[1:4] if v is not None and np.isfinite(v)) for c in CP))
a.set_title("beam radius at each checkpoint", fontsize=10.5)
a.legend(handles=hd, frameon=False, fontsize=8.5, ncol=4, loc="upper left")
a.grid(axis="y", alpha=0.25)
fig.suptitle(f"s10  beam radius from the start of the beams to the end ({S.F0:g} GHz).  Radius = sqrt(2<r^2>): "
             f"= w for a Gaussian, sqrt2 x w for an l = +-1 ring", fontsize=13)
fig.text(0.05, 0.012, "Why the beam arriving at M1 is wider than the ring mode (grey): the SPP gives a Gaussian a sharp "
         "phase step at the centre, so a few % of its power goes into wider rings (p = 2, 4, ...) that spread faster. "
         "sqrt(2<r^2>) counts this wide, weak light strongly.\nThe ring keeps only the LG(0,+1) mode, so inside the "
         "ring and in the transmitted beam the radius follows the ring mode; the wide light stays in the reflected beam.",
         fontsize=9, color="0.3", va="bottom")
out = os.path.join(C.D_FIGS, "s10_beam_widths.png")
plt.savefig(out, dpi=105)
print(f"   wrote {out} and outputs/beam_widths.txt")
