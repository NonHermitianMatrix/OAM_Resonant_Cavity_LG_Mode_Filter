#!/usr/bin/env python
"""
s06_ring_design.py -- design of the ring cavity that passes l = +1 and rejects l = -1 (276 GHz).

Resonance of LG(p,l) in a ring with an image rotator (rotation alpha per lap):
    k L - (2p + |l| + 1) psi - l alpha + arg(r_lap) = 2 pi q
  L = lap length, psi = Gouy phase per lap. l = +1 and l = -1 have the same |l|, so only
  -l alpha separates them: their round-trip phases differ by 2 alpha (pi for alpha = 90 deg),
  the farthest possible from resonance.

The cavity mode is matched to the incoming beam without a lens: its waist (at the prisms,
middle of the long arm) has the Rayleigh range z_Rb of the beam basis (waist w_b at the SPPs)
and M1 sits 150 lambda after it, where the incoming beam has the same q = 150 lambda + i z_Rb.
Two curved mirrors (focal f = R_c/2) at u from the waist, short arm a between them:
    g = (f^2 - u^2 - z_Rb^2)/((f-u)^2 + z_Rb^2),  a = f (1 - g)   (keeps the waist z_Rb)
Each f gives one ring and one psi; the chosen one has the least transmitted share of all the
other modes in the merged beam at the setting for l = +1 (Airy, finesse of the lap).

Output: outputs/ring/ring_design.json, outputs/figs/s06_ring_design.png
"""
import math
import os

import numpy as np

import ls_common as S
import oam_common as C

S.ensure_dirs()
C.clean_figs("s06")
C.banner(f"s06  ring cavity design at {S.F0:g} GHz: pass l = {S.L_T:+d}, rotation {S.ROT_DEG:g} deg per lap")
lam, alpha = S.LAM, math.radians(S.ROT_DEG)

# ----------------------------------------------------------------------------- mirrors
M = C.mirror()
R1 = abs(M["r_in"]) ** 2
R_lap = R1 ** 2 * S.HR_R ** 2 * S.PRISM_T          # power left after one lap (M1, M4, M2, M3, prisms)
g_lap = math.sqrt(R_lap)                           # field amplitude left after one lap
F = math.pi * math.sqrt(g_lap) / (1 - g_lap)       # finesse (= pi sqrt(R)/(1-R) of a two-mirror cavity)
print(f"   M1, M4 (Meep Bragg mirror): |r|^2 = {R1:.4f}, |t|^2 = {abs(M['t'])**2:.4f};  M2, M3: R = {S.HR_R:g};  "
      f"prisms: T = {S.PRISM_T:g}")
print(f"   power left after one lap {R_lap:.4f} -> finesse F = {F:.1f}")

# ----------------------------------------------------------------------------- merged beam content
# cavity basis at the SPP plane: LG(p, m) with waist w_b (flat); the ring is matched to it
ms = np.arange(-C.M_MAX, C.M_MAX + 1)
ps = np.arange(0, 21)
nr = 3000
r = (np.arange(nr) + 0.5) * S.R_PLATE_MM / nr
wr = 2 * np.pi * r * (S.R_PLATE_MM / nr)
g = math.sqrt(2 / math.pi) / S.W0_MM * np.exp(-r ** 2 / S.W0_MM ** 2)
ov = np.array([C.lg_radial_all(abs(m), ps[-1], S.W_B, r) @ (g * wr) for m in ms])      # [m, p]
amp = {}
for l in (S.L_A, S.L_B):
    amp[l] = C.plate_coeffs(l, [S.F0], ms)[0][:, None] * ov                            # [m, p]
if S.COMBINER == "ideal":
    P = np.abs(amp[S.L_A]) ** 2 + np.abs(amp[S.L_B]) ** 2
else:
    P = np.abs((amp[S.L_A] + amp[S.L_B]) / math.sqrt(2)) ** 2
P = P * S.P_BEAM_W
Ptot = P.sum()
pw = {(int(p), int(m)): float(P[i, j]) for i, m in enumerate(ms) for j, p in enumerate(ps)
      if P[i, j] > 1e-7 * Ptot}
print(f"   merged beam (combiner = {S.COMBINER}): {Ptot:.4f} W in the cavity modes; largest:")
for (p, m), v in sorted(pw.items(), key=lambda kv: -kv[1])[:6]:
    print(f"      LG(p={p}, l={m:+d}): {100*v/Ptot:6.2f} %")

# ----------------------------------------------------------------------------- Gouy phase and geometry
def airy_rel(d):
    return 1.0 / (1.0 + (2 * F / math.pi) ** 2 * np.sin(np.asarray(d) / 2) ** 2)


def detune(p, m, psi):
    """Round-trip phase of LG(p,m) minus that of the target LG(0, L_T)."""
    return (2 * p + abs(m) - abs(S.L_T)) * psi + (m - S.L_T) * alpha


def leak(psi):
    num = den = 0.0
    for (p, m), v in pw.items():
        if (p, m) == (0, S.L_T):
            continue
        num += v * airy_rel(detune(p, m, psi))
        den += v
    return num / max(den, 1e-300)


fs, as_, psis = S.ring_family(S.U_ARM, S.ZR_B, S.GAP_LAM * lam)
lk = np.array([leak(p) for p in psis])
best = lk.min()
ok = np.where(lk <= 1.05 * best)[0]
i = ok[np.argmin(as_[ok])]                           # within 5 % of the best: the shortest ring
f, a, psi = float(fs[i]), float(as_[i]), float(psis[i])
u = S.U_ARM
s1 = u - S.Z_PROP                                    # M1 -> M2 and M3 -> M4
L_lap = 2 * u + a
FSR = C.C_SI * 1e3 / L_lap / 1e9                     # GHz
pos = dict(M1=S.Z_PROP, M2=u, M3=u + a, M4=2 * u + a - S.Z_PROP)   # along the lap from the waist
zq, qq = S.q_along_lap(f, a, u)
w_at = {k: S.w_of_q(qq[np.argmin(np.abs(zq - v))]) for k, v in pos.items()}
a_ap = C.modes_radius(max(w_at.values()), C.AP_LOSS)
print(f"\n   {len(psis)} rings keep the waist z_R = {S.ZR_B:.2f} mm at the prisms; chosen: Gouy phase per lap "
      f"psi = {psi/math.pi:.4f} pi, leak of all other modes {best:.2e}")
print(f"   curved mirrors M2, M3: radius R_c = 2f = {2*f:.2f} mm;  arms: M1->M2 = M3->M4 = {s1:.2f} mm, "
      f"M2->M3 = {a:.2f} mm, M4->prisms->M1 = {2*S.Z_PROP:.2f} mm;  lap L = {L_lap:.2f} mm")
print(f"   FSR = c/L = {1e3*FSR:.2f} MHz, linewidth = FSR/F = {1e3*FSR/F:.2f} MHz;  mode waist w_b = {S.W_B:.3f} mm "
      f"at the prisms; spot at M1/M4 {w_at['M1']:.2f} mm, at M2/M3 {w_at['M2']:.2f} mm;  mirror radius {a_ap:.1f} mm")
d_m = detune(0, -S.L_T, psi)
print(f"   l = {-S.L_T:+d} (p = 0) is {abs(math.remainder(d_m, 2*math.pi)):.3f} rad off resonance -> transmitted "
      f"{airy_rel(d_m):.2e} of the l = {S.L_T:+d} peak")

out = dict(f0_ghz=S.F0, lam_mm=lam, L_A=S.L_A, L_B=S.L_B, L_T=S.L_T, rot_deg=S.ROT_DEG, combiner=S.COMBINER,
           W0_mm=S.W0_MM, w_b_mm=S.W_B, zR_b_mm=S.ZR_B, Z_prop_mm=S.Z_PROP, u_mm=u, s1_mm=s1, a_mm=a,
           f_mm=f, Rc_mm=2 * f, L_lap_mm=L_lap, psi=psi, fsr_ghz=FSR, finesse=F, R_lap=R_lap,
           linewidth_mhz=1e3 * FSR / F, aperture_mm=a_ap, positions_mm=pos, w_at_mm=w_at, leak=best,
           r_in=C.cjson(M["r_in"]), r_out=C.cjson(M["r_out"]), t=C.cjson(M["t"]), t_rev=C.cjson(M["t_rev"]),
           r_hr=-math.sqrt(S.HR_R), t_prism=math.sqrt(S.PRISM_T),
           input_modes={f"{p},{m}": v for (p, m), v in pw.items()})
C.jsave(S.RING_JSON, out)

# ----------------------------------------------------------------------------- figure
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(2, 2, figsize=(15, 10))
a0 = ax[0, 0]
a0.semilogy(psis / math.pi, lk, ".", ms=2, color="#1f5aa6")
a0.semilogy([psi / math.pi], [best], "o", mfc="none", color="k", ms=10, label=f"chosen: psi = {psi/math.pi:.3f} pi")
a0.set_xlabel("Gouy phase per lap  psi / pi  (each point: one ring with the right mode size)")
a0.set_ylabel(f"share of the other modes transmitted\n(cavity set for l = {S.L_T:+d})")
a0.set_title("choice of the ring geometry", fontsize=10)
a0.legend(frameon=False)

a1 = ax[0, 1]
z_in = np.linspace(0, S.Z_PROP, 200)
w_in = np.array([S.w_of_q(complex(z, S.ZR_B)) for z in z_in])
zl = zq + S.Z_PROP                                    # lap positions measured from M1 ...
wl = np.array([S.w_of_q(q) for q in qq])
# unfold: plates (0) -> M1 (Z_PROP) -> M2 -> M3 -> M4 -> prisms -> M1, as distance travelled
lap_from_M1 = (zq - S.Z_PROP) % L_lap
o = np.argsort(lap_from_M1)
xl = S.Z_PROP + lap_from_M1[o]
for fac, lab, ls in ((1.0, "LG(0,0) radius of the mode", "-"), (math.sqrt(2.0), "LG(0,1) radius (sqrt2 x)", "--")):
    a1.plot(z_in, fac * w_in, color="#2e7d4f", ls=ls)
    a1.plot(xl, fac * wl[o], color="#1f5aa6", ls=ls, label=lab)
marks = [(0, "SPPs + beam splitter"), (S.Z_PROP, "M1 (input)")]
for k in ("M2", "M3", "M4"):
    marks.append((S.Z_PROP + (pos[k] - S.Z_PROP) % L_lap, k + (" (output)" if k == "M4" else " (curved)")))
marks.append((S.Z_PROP + (0 - S.Z_PROP) % L_lap, "prisms"))
marks.append((S.Z_PROP + L_lap, "M1"))
for x, lab in marks:
    a1.axvline(x, color="0.6", lw=0.8)
    a1.text(x, 0.3, " " + lab, rotation=90, fontsize=8, va="bottom")
a1.axhline(a_ap, color="0.3", ls="-.", lw=1, label=f"mirror radius {a_ap:.0f} mm")
a1.set_xlabel("distance along the beam (mm): 150 lambda of free space (green), then one lap of the ring (blue)")
a1.set_ylabel("beam radius (mm)")
a1.set_title(f"beam radius along the path at {S.F0:g} GHz", fontsize=10)
a1.legend(frameon=False, fontsize=8)

a2 = ax[1, 0]
dL = np.linspace(-lam / 2, lam / 2, 8001)
d = 2 * np.pi * dL / lam
cols = {S.L_T: "#1f5aa6", -S.L_T: "#c0392b"}
other = np.zeros_like(d)
for (p, m), v in pw.items():
    T = v / Ptot * airy_rel(d - detune(p, m, psi))
    if p == 0 and m in cols:
        a2.semilogy(dL * 1e3, T, color=cols[m], lw=1.6, label=f"l = {m:+d}, p = 0")
    else:
        other += T
a2.semilogy(dL * 1e3, other, color="0.5", lw=1, label="all other modes")
a2.axvline(0, color="k", ls="--", lw=0.8)
a2.set_xlabel("change of the lap length (um), one free spectral range = lambda")
a2.set_ylabel("transmitted share of the merged beam (prediction)")
a2.set_ylim(1e-6, 1)
a2.set_title(f"prediction: l = {S.L_T:+d} and l = {-S.L_T:+d} resonate lambda x {S.ROT_DEG/180:.2f} apart; "
             "dashed: operating point", fontsize=10)
a2.legend(frameon=False, fontsize=8)

a3 = ax[1, 1]
P_ = {"M1": (0, 0), "M2": (0, 1), "M3": (1.6, 1), "M4": (1.6, 0)}
xs = [P_[k][0] for k in ("M1", "M2", "M3", "M4", "M1")]
ys = [P_[k][1] for k in ("M1", "M2", "M3", "M4", "M1")]
a3.plot(xs, ys, color="#c0392b", lw=2)
for k, (x, y) in P_.items():
    a3.plot(x, y, "s", ms=14, color="#1f5aa6" if k in ("M2", "M3") else "0.35")
    a3.text(x + (-0.12 if x == 0 else 0.12), y + (0.1 if y else -0.12), k + {"M1": " input (flat)", "M2": " curved",
            "M3": " curved", "M4": " output (flat)"}[k], ha="center", fontsize=9)
for x in (0.6, 1.0):
    a3.add_patch(plt.Polygon([[x - 0.12, -0.05], [x + 0.12, -0.05], [x + 0.06, 0.05], [x - 0.06, 0.05]],
                             color="#2e7d4f", alpha=0.7))
a3.text(0.8, -0.2, f"Dove prisms (rotate {S.ROT_DEG:g} deg per lap)", ha="center", fontsize=9, color="#2e7d4f")
a3.annotate("", xy=(0, 0), xytext=(-0.6, -0.45), arrowprops=dict(arrowstyle="->", lw=2))
a3.text(-0.62, -0.55, "merged beam\n(l = +1 and -1)", fontsize=8, ha="center")
a3.annotate("", xy=(2.2, -0.45), xytext=(1.6, 0), arrowprops=dict(arrowstyle="->", lw=2, color="#1f5aa6"))
a3.text(2.2, -0.58, "transmitted (l = +1)", fontsize=8, ha="center", color="#1f5aa6")
a3.annotate("", xy=(-0.6, 0.45), xytext=(0, 0), arrowprops=dict(arrowstyle="->", lw=2, color="#c0392b"))
a3.text(-0.6, 0.52, "reflected (l = -1)", fontsize=8, ha="center", color="#c0392b")
a3.text(0.8, 1.15, f"M2-M3: {a:.0f} mm", ha="center", fontsize=8)
a3.text(0.8, 0.1, f"M4-M1: {2*S.Z_PROP:.0f} mm", ha="center", fontsize=8)
a3.text(-0.05, 0.5, f"{s1:.0f} mm", ha="right", fontsize=8)
a3.text(1.65, 0.5, f"{s1:.0f} mm", ha="left", fontsize=8)
a3.set_xlim(-1.1, 2.6)
a3.set_ylim(-0.8, 1.35)
a3.axis("off")
a3.set_title("ring cavity (not to scale); 4 mirrors + 2 prism reflections = 6: the picture is rotated, "
             "not mirrored", fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(C.D_FIGS, "s06_ring_design.png"), dpi=105)
print(f"\n   wrote {S.RING_JSON} and outputs/figs/s06_ring_design.png")
