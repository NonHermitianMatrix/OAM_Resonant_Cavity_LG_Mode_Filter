#!/usr/bin/env python
"""
s07_ring_foxli.py -- the full simulation at 276 GHz (2D Fourier optics + Fox-Li round trips).

  1. two Gaussian beams (waist W0, P_BEAM_W each) at the SPP plane
  2. SPP l = +1 on beam A, SPP l = -1 on beam B: HDPE staircases (18 facets per 2 pi), thin
     element per facet t_slab(h) e^{-ikh} with the QE/Phonopy eps of HDPE (s03)
  3. 50/50 beam splitter: E = (E_A + E_B)/sqrt2 (the other half leaves by its second port)
  4. exact angular-spectrum propagation over 150 lambda to M1
  5. ring cavity, Fox-Li round trips: enters through M1 (t), M1 -> M2 (curved, R_c) -> M3 (curved)
     -> M4 (output, |r|^2 from Meep) -> prisms (rotate the picture by ROT_DEG) -> M1 (r) -> ...
     mirror apertures, spherical mirror phase, mirror r and t from the Meep Bragg mirror (s05)
  6. pass 1: records the field leaving M4 on every lap -> output vs cavity length (one FSR),
     operating point = the length where l = L_TARGET comes out strongest
  7. pass 2: the steady state at that length: intracavity, at the prisms, transmitted, reflected

Monitors (outputs/fields/mon_<name>.npz): in_A, in_B, spp_A, spp_B, merged (SPP plane),
ring_input (at M1, after 150 lambda), intracavity (inside M1), prisms (at the prisms),
transmitted (after M4), reflected (from M1).
Output: outputs/ring/scan.npz, outputs/ring/results.json
"""
import json
import math
import os
import time

import numpy as np

import ls_common as S
import oam_common as C

S.ensure_dirs()
t0 = time.time()
Dz = json.load(open(S.RING_JSON))
C.banner(f"s07  two beams l = {S.L_A:+d}, {S.L_B:+d} -> merged -> {S.Z_PROP_LAM:g} lambda -> ring cavity "
         f"(pass l = {S.L_T:+d}), {S.F0:g} GHz")
lam, k = S.LAM, S.K0
u, s1, a_len, Rc, a_ap = Dz["u_mm"], Dz["s1_mm"], Dz["a_mm"], Dz["Rc_mm"], Dz["aperture_mm"]
r_in, r_out = complex(*Dz["r_in"]), complex(*Dz["r_out"])
t_f, t_b = complex(*Dz["t"]), complex(*Dz["t_rev"])
r_hr, t_pr = Dz["r_hr"], Dz["t_prism"]
kap2 = 0.5 * C.EPS0_SI * C.C_SI * 1e-6


def pw(E, dx):
    return float(np.sum(np.abs(E) ** 2)) * dx ** 2 * kap2


def basis(z):
    """(w, Rc) of the cavity basis at distance z after a waist (z < 0: before it)."""
    return C.q_to_wR(complex(z, S.ZR_B))


# ----------------------------------------------------------------------------- 1-3 at the SPP plane
dxf = lam / 8
nf = int(math.ceil(2.04 * S.R_PLATE_MM / dxf)) | 1
xf = (np.arange(nf) - nf // 2) * dxf
Xf, Yf = np.meshgrid(xf, xf, indexing="ij")
inside = np.hypot(Xf, Yf) <= S.R_PLATE_MM
EA = S.gaussian(Xf, Yf, S.W0_MM, S.P_BEAM_W)
EB = S.gaussian(Xf, Yf, S.W0_MM, S.P_BEAM_W)
SA = EA * C.plate_map(S.L_A, S.F0, Xf, Yf) * inside
SB = EB * C.plate_map(S.L_B, S.F0, Xf, Yf) * inside
EM = (SA + SB) * (1.0 if S.COMBINER == "ideal" else 1 / math.sqrt(2))
for name, E, st, w, R in (("in_A", EA, f"beam A (Gaussian)", S.W0_MM, math.inf),
                          ("in_B", EB, f"beam B (Gaussian)", S.W0_MM, math.inf),
                          ("spp_A", SA, f"after SPP l = {S.L_A:+d}", S.W_B, math.inf),
                          ("spp_B", SB, f"after SPP l = {S.L_B:+d}", S.W_B, math.inf),
                          ("merged", EM, "merged (beam splitter)", S.W_B, math.inf)):
    C.save_monitor(name, E, None, xf, stage=st, z_mm=0.0, w_mm=w, Rc_mm=R)
    print(f"   {st:28s} {pw(E, dxf):.4f} W")

# ----------------------------------------------------------------------------- 4 to M1
dx = C.DX_LAM * lam
w_M1, Rc_M1 = basis(S.Z_PROP)
half_in = 1.1 * C.lg_radius(0, 12, w_M1, 1e-6)
n = S.odd_fast(max(C.K_WIN * 2 * a_ap, 2 * half_in) / dx)
G = C.Grid(n, dx)
print(f"   propagation grid {n} x {n}, dx = {dx:.3f} mm ({C.DX_LAM:g} lambda), window {n*dx:.0f} mm")
E_in = G.prop(G.from_meep(EM, xf * 1e3, xf * 1e3), S.Z_PROP)
C.save_monitor("ring_input", E_in, None, G.x, stage=f"at M1 ({S.Z_PROP_LAM:g} lambda later)",
               z_mm=S.Z_PROP, w_mm=w_M1, Rc_mm=Rc_M1)
print(f"   at M1 after {S.Z_PROP:.1f} mm: {pw(E_in, dx):.4f} W")
del EA, EB, SA, SB, EM, Xf, Yf

# ----------------------------------------------------------------------------- 5 ring cavity
AP = (G.R <= a_ap).astype(float)
PH = C.mirror_phase(G, Rc, inside=True)
LREC = np.arange(-S.LMAX_SPEC, S.LMAX_SPEC + 1)
lall = np.rint(np.fft.fftfreq(C.NTH) * C.NTH).astype(int)
il_rec = np.array([np.where(lall == l)[0][0] for l in LREC])
NR = int(math.ceil(2 * a_ap / dx))
r_rec = (np.arange(NR) + 0.5) * a_ap / NR
wr = 2 * np.pi * r_rec * (a_ap / NR)
ic = np.where(np.abs(G.x) <= a_ap + 4 * dx)[0]
SL = slice(ic[0], ic[-1] + 1)
X0C = float(G.x[ic[0]])


def lprof(U):
    return C.azimuthal_coeffs(U[SL, SL], X0C, dx, r_rec, C.NTH)[:, il_rec].T          # [l, r]


def one_lap(a, phase=1.0):
    """a: field just inside M1, heading to M2. Returns the field arriving at M4 (inside), at the
    prisms (before rotation), arriving at M1 (inside), and the next a."""
    b = G.prop(a, s1) * AP * PH * r_hr                    # M2
    b = G.prop(b, a_len) * AP * PH * r_hr                 # M3
    b4 = G.prop(b, s1) * AP                               # at M4
    wst = G.prop(b4 * r_in, S.Z_PROP)                     # at the prisms (waist)
    b1 = G.prop(S.rotate(wst, S.ROT_DEG, G) * t_pr * phase, S.Z_PROP) * AP     # at M1
    return b4, wst, b1, b1 * r_in


a0 = t_f * AP * E_in
P0 = pw(a0, dx)
NMAX = C.knob("N_LAPS_MAX", 4000, int)
rec, a = [], a0.copy()
for nl in range(NMAX):
    b4, _, _, a = one_lap(a)
    rec.append(lprof(b4).astype(np.complex64))
    if pw(a, dx) < C.RT_TOL * P0:
        break
rec = np.array(rec)                                       # [laps, l, r] field arriving at M4
nlap = rec.shape[0]
print(f"   pass 1: {nlap} laps (entered the cavity {P0:.4f} W)  ({time.time()-t0:.0f} s)")

# ----------------------------------------------------------------------------- 6 scan over one FSR
NF = 4096
Sx = NF * np.fft.ifft(rec.astype(complex), n=NF, axis=0)  # sum_n rec_n e^{+i n delta}
P_scan = kap2 * np.abs(t_b) ** 2 * np.sum(np.abs(Sx) ** 2 * wr[None, None, :], axis=2)    # [delta, l] W
delta = 2 * np.pi * np.arange(NF) / NF
it = int(np.where(LREC == S.L_T)[0][0])
j = int(np.argmax(P_scan[:, it]))
y = P_scan[[(j - 1) % NF, j, (j + 1) % NF], it]
den = y[0] - 2 * y[1] + y[2]
dstar = 2 * np.pi * (j + (0.5 * (y[0] - y[2]) / den if den != 0 else 0.0)) / NF
dL = (delta + np.pi) % (2 * np.pi) - np.pi
np.savez_compressed(os.path.join(S.D_RING, "scan.npz"), delta=delta, dL_um=dL / k * 1e3, P=P_scan, l=LREC,
                    dstar=dstar, dL_star_um=((dstar + np.pi) % (2 * np.pi) - np.pi) / k * 1e3, nlap=nlap)
print(f"   operating point: lap longer by {((dstar+np.pi)%(2*np.pi)-np.pi)/k*1e3:+.3f} um "
      f"(l = {S.L_T:+d} strongest at the output)")

# ----------------------------------------------------------------------------- 7 steady state
ph = np.exp(1j * dstar)
E_T = np.zeros_like(E_in)
E_C = np.zeros_like(E_in)
E_W = np.zeros_like(E_in)
E_R = r_out * E_in
a = a0.copy()
for nl in range(nlap):
    E_C += a
    b4, wst, b1, a = one_lap(a, ph)
    E_T += t_b * b4
    E_W += wst
    E_R += t_b * b1
wW, RW = basis(0.0)
wT, RT = basis(-S.Z_PROP)
for name, E, st, z, w, R in (("intracavity", E_C, "inside the ring, at M1", S.Z_PROP, w_M1, Rc_M1),
                             ("prisms", E_W, "inside the ring, at the prisms", S.Z_PROP + Dz["L_lap_mm"] - S.Z_PROP, wW, RW),
                             ("transmitted", E_T, "transmitted (after M4)", S.Z_PROP + Dz["positions_mm"]["M4"]
                              - S.Z_PROP, wT, RT),
                             ("reflected", E_R, "reflected (from M1)", S.Z_PROP, w_M1, Rc_M1)):
    C.save_monitor(name, E, None, G.x, stage=st, z_mm=z, w_mm=w, Rc_mm=R)

# ----------------------------------------------------------------------------- numbers
sp = {nm: C.oam_spectrum([E], G.x, r_max=0.95 * G.x[-1], lmin=-S.LMAX_SPEC, lmax=S.LMAX_SPEC)
      for nm, E in (("in", E_in), ("T", E_T), ("R", E_R))}


def Pl(s, l):
    return float(s["P"][s["l"] == l][0]) * s["total_grid"] / max(s["total"], 1e-300)


Pin_t, Pin_o = Pl(sp["in"], S.L_T), Pl(sp["in"], -S.L_T)
Pt_t, Pt_o = Pl(sp["T"], S.L_T), Pl(sp["T"], -S.L_T)
T_t, T_o = Pt_t / max(Pin_t, 1e-300), Pt_o / max(Pin_o, 1e-300)
res = dict(nlap=nlap, dL_star_um=((dstar + np.pi) % (2 * np.pi) - np.pi) / k * 1e3,
           P_in_W=pw(E_in, dx), P_T_W=pw(E_T, dx), P_R_W=pw(E_R, dx), P_C_W=pw(E_C, dx),
           P_in_l={int(l): Pl(sp["in"], l) for l in LREC}, P_T_l={int(l): Pl(sp["T"], l) for l in LREC},
           P_R_l={int(l): Pl(sp["R"], l) for l in LREC},
           T_target=T_t, T_other_sign=T_o, extinction_dB=10 * math.log10(max(T_t, 1e-300) / max(T_o, 1e-300)),
           purity_T=Pt_t / max(pw(E_T, dx), 1e-300), grid=n, dx_mm=dx)
C.jsave(os.path.join(S.D_RING, "results.json"), res)
print(f"\n   at the operating point:")
print(f"      l = {S.L_T:+d}: {Pin_t:.4f} W in -> {Pt_t:.4f} W out (T = {T_t:.3f})")
print(f"      l = {-S.L_T:+d}: {Pin_o:.4f} W in -> {Pt_o:.2e} W out (T = {T_o:.2e})  -> rejection "
      f"{res['extinction_dB']:.1f} dB")
print(f"      transmitted beam: {res['P_T_W']:.4f} W, {100*res['purity_T']:.2f} % l = {S.L_T:+d};  reflected "
      f"{res['P_R_W']:.4f} W;  circulating at M1 {res['P_C_W']:.3f} W")
print(f"   wrote outputs/fields/mon_*.npz, outputs/ring/scan.npz, results.json  ({time.time()-t0:.0f} s)")
