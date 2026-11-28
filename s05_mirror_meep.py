#!/usr/bin/env python
"""
s05_mirror_meep.py -- the Fabry-Perot mirrors over the WHOLE input band (F_MIN..F_MAX):
light-matter interaction in Meep, one broadband pulse, r(f) and t(f) at every frequency.

Same method as the clinochlore pipeline (s08/s11 there); the silicon eps(f) comes
from QE + Phonopy (s01-s03):
  * the material is a dispersive model eps(f) = eps_inf + Lorentz terms (+ loss),
    put into Meep as LorentzianSusceptibility / D_conductivity;
  * the beam at the mirror (w ~ 13 mm >> lambda = 1.1 mm) is treated as a plane
    wave in a quasi-1D Meep cell;
  * a vacuum run is the reference; the slab run gives r and t;
  * an exact transfer-matrix (TMM) calculation with the SAME eps(f) checks Meep.

Mirror = Bragg stack (H L)^(N-1) H, H = high-index plate (default HR silicon),
L = vacuum gap, odd quarter-wave thicknesses. It is computed for light from the
outside and from the inside (cavity side). Reference planes are the two outer
surfaces of the stack.

The layers are designed at FREQ_GHZ (lambda0); away from it the stack reflects less: the
finesse F(f) = pi sqrt(R)/(1-R) and the mirror phase arg r(f) used by s08 come from here.

Output: outputs/mirror/mirror_bb.npz (r_in, r_out, t, t_rev on the band, Meep and TMM),
        outputs/mirror/mirror_rt.json (values at FREQ_GHZ, band summary),
        outputs/figs/s05_mirror.png
Run   : python s05_mirror_meep.py          (serial; seconds)
"""
import math
import os
import sys

import json

import numpy as np

import oam_common as C

import meep as mp

C.ensure_dirs()
mp.verbosity(0)
C.require_dft(C.MIRROR_HIGH)

DF_GHZ = C.knob("DF_MIRROR_GHZ", 0.5)       # DFT step; f0 is one of the samples
f_lo_g, f_hi_g = 0.95 * C.F_MIN_GHZ, 1.05 * C.F_MAX_GHZ
n_lo = int(math.ceil((C.FREQ_GHZ - f_lo_g) / DF_GHZ))
n_hi = int(math.ceil((f_hi_g - C.FREQ_GHZ) / DF_GHZ))
fg_all = C.FREQ_GHZ + DF_GHZ * np.arange(-n_lo, n_hi + 1)
freqs = fg_all * 1e9 / C.C_UM_S
NF = len(freqs)
i0 = n_lo

layers = C.mirror_layers()
d_tot = sum(d for _, d in layers)
lam_max = 1.0 / freqs[0]
DPML = 1.5 * lam_max
LAM = C.LAM0_UM


def layout():
    z0 = 0.0                                   # cell edge = a grid point
    z_src = z0 + DPML + 0.25 * LAM
    z_r = C.off_grid(z_src + 0.5 * LAM, z0, C.RES_1D)     # monitors between grid points
    z_s = z_r + 1.0 * LAM
    z_e = z_s + d_tot
    z_t = C.off_grid(z_e + 1.0 * LAM, z0, C.RES_1D)
    L = np.ceil((z_t + 0.25 * LAM + DPML) * C.RES_1D) / C.RES_1D   # whole pixels
    return dict(z_src=z_src, z_r=z_r, z_s=z_s, z_e=z_e, z_t=z_t, L=L)


G = layout()
SHIFT = -G["L"] / 2      # Meep cell is centred on 0


# sub-bands: one Gaussian pulse each. Meep's GaussianSource has the spectrum
# exp(-(2 pi (f - fc))^2 / (2 fwidth^2)), i.e. a width fwidth/(2 pi): one pulse cannot cover
# 150-500 GHz without a large DC part (a DC part leaves a static field in 1D). Each sub-band
# pulse keeps >= 0.45 of its peak amplitude at the sub-band edges and no DC.
SUB_GHZ = C.knob("SUB_MIRROR_GHZ", 100.0)
NSUB = max(1, int(math.ceil((fg_all[-1] - fg_all[0]) / SUB_GHZ)))
edges = np.linspace(fg_all[0], fg_all[-1] + 1e-9, NSUB + 1)
SUBS = [np.where((fg_all >= edges[i]) & (fg_all < edges[i + 1]))[0] for i in range(NSUB)]
SUBS[-1] = np.where(fg_all >= edges[-2])[0]


def run(stack):
    """stack = list of (material, d) from the illuminated side, or None (vacuum).
    One Meep run per sub-band; returns the DFT fields at every frequency of the band."""
    out = {k: np.zeros(NF, complex) for k in ("z_r", "z_t")}
    for idx in SUBS:
        r1 = run_sub(stack, idx)
        for k in out:
            out[k][idx] = r1[k]
    return out


def run_sub(stack, idx):
    geom = []
    if stack:
        z = G["z_s"]
        for mat, d in stack:
            if mat != "vacuum":
                geom.append(mp.Block(size=mp.Vector3(mp.inf, mp.inf, d),
                                     center=mp.Vector3(z=z + d / 2 + SHIFT),
                                     material=C.meep_medium(mat, C.meep_dt_s(C.RES_1D))))
            z += d
    fr = freqs[idx]
    fc = 0.5 * (fr[0] + fr[-1])
    fw = 2 * np.pi * (0.5 * (fr[-1] - fr[0]) / 1.25 + 1e-12)
    src = [mp.Source(mp.GaussianSource(frequency=fc, fwidth=fw),
                     component=mp.Ex, center=mp.Vector3(z=G["z_src"] + SHIFT))]
    sim = mp.Simulation(cell_size=mp.Vector3(0, 0, G["L"]), dimensions=1,
                        boundary_layers=[mp.PML(DPML)], geometry=geom, sources=src,
                        resolution=C.RES_1D, default_material=mp.vacuum)
    mons = {k: sim.add_dft_fields([mp.Ex], fr, center=mp.Vector3(z=G[k] + SHIFT),
                                  size=mp.Vector3())
            for k in ("z_r", "z_t")}
    sim.run(until_after_sources=mp.stop_when_fields_decayed(
        50, mp.Ex, mp.Vector3(z=G["z_t"] + SHIFT), 1e-11))
    out = {}
    for k, m in mons.items():
        out[k] = np.array([complex(np.squeeze(sim.get_dft_array(m, mp.Ex, i)))
                           for i in range(len(fr))])
    return out


tmm = C.tmm


C.banner(f"s05  Bragg mirror, designed at {C.FREQ_GHZ:g} GHz, over {fg_all[0]:.1f}-{fg_all[-1]:.1f} GHz "
         f"({NF} frequencies)")
print(f"   stack (H L)^{C.MIRROR_NH-1} H: d_H = {C.MIRROR_ORDER_H} lambda/(4 n_H), "
      f"d_L = {C.MIRROR_ORDER_L} lambda/(4 n_L);  1D resolution {C.RES1D_PPL:g} px/lambda")
for mat, d in layers:
    n0 = C.n_index(mat)
    print(f"   layer {mat:14s} d = {d:8.2f} um   n(f0) = {n0.real:.4f} + {n0.imag:.3e}i"
          f"   [{C.MATERIALS[mat]['ref']}]")
print(f"   total thickness {d_tot:.1f} um;  1D cell {G['L']:.0f} um at {C.RES_1D:.4f} px/um;  "
      f"{NSUB} sub-band pulses of ~{SUB_GHZ:g} GHz")

ref = run(None)
# numerical wavenumber from the vacuum run (removes grid dispersion)
dz = G["z_t"] - G["z_r"]
k_an = 2 * np.pi * freqs
ph = np.angle(ref["z_t"] / ref["z_r"]) - k_an * dz
k_num = k_an + np.angle(np.exp(1j * ph)) / dz

res = {}
for side, stack in (("out", layers), ("in", layers[::-1])):
    tot = run(stack)
    r = (tot["z_r"] - ref["z_r"]) / ref["z_r"] * np.exp(-2j * k_num * (G["z_s"] - G["z_r"]))
    t = tot["z_t"] / ref["z_t"] * np.exp(1j * k_num * d_tot)
    r_a, t_a = tmm(stack, freqs)
    res[side] = dict(r=r, t=t, r_tmm=r_a, t_tmm=t_a)
    dr = np.max(np.abs(r - r_a))
    dt = np.max(np.abs(t - t_a))
    print(f"   light from the {side:3s}side: Meep vs TMM over {freqs[0]*C.C_UM_S/1e9:.0f}-"
          f"{freqs[-1]*C.C_UM_S/1e9:.0f} GHz: max|dr| = {dr:.2e}, max|dt| = {dt:.2e}")

r_o, r_i = res["out"]["r"][i0], res["in"]["r"][i0]
t_f, t_b = res["out"]["t"][i0], res["in"]["t"][i0]
R, T = abs(r_i) ** 2, abs(t_f) ** 2
A = 1 - R - T
Fin = np.pi * np.sqrt(R) / (1 - R)
print(f"\n   at {C.FREQ_GHZ:g} GHz (Meep):")
print(f"     r_out = {r_o:.5f}   |r|^2 = {abs(r_o)**2:.5f}")
print(f"     r_in  = {r_i:.5f}   |r|^2 = {R:.5f}   arg = {np.angle(r_i):+.4f} rad")
print(f"     t     = {t_f:.5f}   |t|^2 = {T:.5f}   (reverse t = {t_b:.5f})")
print(f"     absorption 1-R-T = {A:.2e}")
print(f"     finesse of a cavity with two such mirrors: F = {Fin:.1f}")
Rf = np.abs(res["in"]["r"]) ** 2
Ff = np.pi * np.sqrt(Rf) / np.maximum(1 - Rf, 1e-12)
band = (fg_all >= C.F_MIN_GHZ) & (fg_all <= C.F_MAX_GHZ)
print(f"   over the input band {C.F_MIN_GHZ:g}-{C.F_MAX_GHZ:g} GHz:")
for th in (0.9, 0.5, 0.1):
    sel = band & (Rf >= th)
    print(f"     R >= {th:g} on {DF_GHZ*sel.sum():6.1f} GHz of the {C.F_MAX_GHZ-C.F_MIN_GHZ:g} GHz band")
lo = band & (Rf < 0.1)
if lo.any():
    print("     nearly transparent (R < 0.1) around: " + ", ".join(
        f"{fg_all[i]:.0f}" for i in np.where(lo & np.r_[True, ~lo[:-1]])[0]) + " GHz "
          "(stack layers a whole number of half waves) -> no cavity there")
for deg in (2.0, 5.0):
    r_th, _ = tmm(layers[::-1], np.array([C.F0_MEEP]), np.sin(np.deg2rad(deg)))
    r_00, _ = tmm(layers[::-1], np.array([C.F0_MEEP]))
    print(f"   TMM check: |r({deg:.0f} deg) - r(0)| = {abs(r_th[0]-r_00[0]):.2e} at f0 "
          f"(beam half-angles in the cavity are a few degrees)")
dev_r = float(max(np.max(np.abs(res[s_]["r"] - res[s_]["r_tmm"])[band]) for s_ in res))
dev_t = float(max(np.max(np.abs(res[s_]["t"] - res[s_]["t_tmm"])[band]) for s_ in res))
out = dict(freq_ghz=C.FREQ_GHZ, layers=layers, d_tot_um=d_tot,
           r_out=C.cjson(r_o), r_in=C.cjson(r_i), t=C.cjson(t_f), t_rev=C.cjson(t_b),
           R=R, T=T, A=A, finesse=Fin,
           r_in_tmm=C.cjson(res["in"]["r_tmm"][i0]), t_tmm=C.cjson(res["out"]["t_tmm"][i0]),
           max_dev_r=dev_r, max_dev_t=dev_t, res_1d=C.RES_1D, high=C.MIRROR_HIGH, low=C.MIRROR_LOW,
           band_ghz=[float(fg_all[0]), float(fg_all[-1])], df_ghz=DF_GHZ,
           finesse_max=float(Ff[band].max()), f_finesse_max=float(fg_all[band][np.argmax(Ff[band])]),
           fingerprint=C.fingerprint("mirror"))
C.jsave(C.MIRROR_JSON, out)
np.savez(C.MIRROR_NPZ, f_ghz=fg_all,
         r_in_meep=res["in"]["r"], r_out_meep=res["out"]["r"], t_meep=res["out"]["t"], t_rev_meep=res["in"]["t"],
         r_in_tmm=res["in"]["r_tmm"], r_out_tmm=res["out"]["r_tmm"], t_tmm=res["out"]["t_tmm"],
         t_rev_tmm=res["in"]["t_tmm"], fingerprint=json.dumps(C.fingerprint("mirror")))

# ---------------------------------------------------------------- figure
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fg = fg_all
fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
a = ax[0]
a.plot(fg, np.abs(res["in"]["r"]) ** 2, color="#1f5aa6", lw=2.2, label="|r|$^2$ Meep")
a.plot(fg, np.abs(res["in"]["r_tmm"]) ** 2, "--", color="#0b1f3a", lw=1, label="|r|$^2$ TMM")
a.plot(fg, np.abs(res["out"]["t"]) ** 2, color="#c0392b", lw=2.2, label="|t|$^2$ Meep")
a.plot(fg, np.abs(res["out"]["t_tmm"]) ** 2, "--", color="#5e1a12", lw=1, label="|t|$^2$ TMM")
a.set_ylabel("power fraction")
a.set_title(f"Bragg mirror {C.MIRROR_NH} x {C.MIRROR_HIGH} ({C.MIRROR_ORDER_H} $\\lambda_0$/4n): "
            f"R = {R:.4f} at {C.FREQ_GHZ:g} GHz", fontsize=10)
a = ax[1]
a.semilogy(fg, Ff, color="#1f5aa6", lw=2)
a.set_ylabel("finesse F = $\\pi\\sqrt{R}$/(1-R) of the cavity")
a.set_title(f"finesse over the band (max {Ff[band].max():.0f} at {fg[band][np.argmax(Ff[band])]:.0f} GHz)",
            fontsize=10)
a = ax[2]
a.plot(fg, np.unwrap(np.angle(res["in"]["r"])), color="#1f5aa6", lw=2.2, label="arg r$_{in}$ (Meep)")
a.plot(fg, np.unwrap(np.angle(res["in"]["r_tmm"])), "--", color="#0b1f3a", lw=1, label="arg r$_{in}$ (TMM)")
a.plot(fg, np.unwrap(np.angle(res["out"]["t"])), color="#c0392b", lw=2.2, label="arg t (Meep)")
a.plot(fg, np.unwrap(np.angle(res["out"]["t_tmm"])), "--", color="#5e1a12", lw=1, label="arg t (TMM)")
a.set_ylabel("phase (rad)")
a.set_title(f"max |Meep - TMM| in the band: r {dev_r:.1e}, t {dev_t:.1e}", fontsize=10)
for a in ax:
    a.axvspan(C.F_MIN_GHZ, C.F_MAX_GHZ, color="#eef3fb", zorder=0)
    a.axvline(C.FREQ_GHZ, color="0.5", lw=0.8)
    a.set_xlabel("frequency (GHz)")
ax[0].legend(frameon=False, fontsize=8)
ax[2].legend(frameon=False, fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(C.D_FIGS, "s05_mirror.png"), dpi=120)
print(f"\n   wrote outputs/mirror/mirror_bb.npz, mirror_rt.json and outputs/figs/s05_mirror.png")
