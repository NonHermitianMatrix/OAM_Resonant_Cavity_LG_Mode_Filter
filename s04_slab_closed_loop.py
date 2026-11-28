#!/usr/bin/env python
"""
s04_slab_closed_loop.py -- light driving the DFT phonons of the plate material, in Meep
(the closed loop of s08-s11 in the clinochlore chain), for a slab as thick as a plate.

Runs (quasi-1D, plane wave, normal incidence):
  0  vacuum                                    -> reference E_vac(f)
  A  closed loop: slab with eps_static only; at every slab grid point one oscillator per
     IR mode m (from s03):  y'' + 2 pi g y' + (2 pi f_m)^2 y = (2 pi f_m)^2 s_m E,
     s_m = sqrt(d_eps_m);  after each Meep step: read E, step the oscillators, and inject
     the current J = dP/dt = sum_m s_m y'  as sources  (dD/dt = curl H - J)
  B  the same oscillators as Meep's built-in LorentzianSusceptibility
  C  analytic slab (transfer matrix) with eps(f) of s03
T(f) = E(f)/E_vac(f) at the monitor. A = B = C checks the light-matter coupling of the
DFT phonons before s06 uses them in 3D (where only B is affordable).

Slab thickness = plate thickness lambda/(n-1); band from 0.3 f0 to the lowest IR mode
x 1.3 (at least 3 f0); grid = PPL_CL pixels per wavelength in the slab at the top of
the band; modes with 2 pi f_m dt >= K_STAB are folded into eps_static (their absorption
at f0 kept as a conductivity, in both Meep runs).
Output: outputs/materials/s04_closed_loop.json, outputs/figs/s04_closed_loop.png
"""
import json
import math
import os
import time

import numpy as np

import oam_common as C
import meep as mp

C.ensure_dirs()
mp.verbosity(0)
C.require_dft(C.SPP_MAT)
C.banner(f"s04  closed loop: light drives the DFT phonons of '{C.SPP_MAT}' (Meep 1D)")
PPL_CL = C.knob("PPL_CL", 40.0)

f0 = C.F0_MEEP
mat = C.MATERIALS[C.SPP_MAT]
lor_all = mat.get("lorentz", [])
f_low = min([fm for fm, _, _ in lor_all], default=3 * f0 * C.C_UM_S) / C.C_UM_S
f_lo, f_hi = 0.3 * f0, max(3 * f0, 1.3 * f_low)
n_hi = abs(np.sqrt(C.eps_model(C.SPP_MAT, np.array([f_hi]))[0]))
res = PPL_CL * n_hi * f_hi                         # px/um
dt_s = C.meep_dt_s(res)
eps_st, keep, im_fold = C.split_modes(C.SPP_MAT, dt_s, with_loss=True)
sig_D = C.meep_medium(C.SPP_MAT, dt_s).D_conductivity_diag.x   # same loss as the Lorentz run
d_slab = C.spp_thickness_um(1)
lam_max = 1 / f_lo
DPML = 1.0 * lam_max
gap = 0.5 * lam_max
L = 2 * DPML + 2 * gap + d_slab
L = math.ceil(L * res) / res
z_src = -L / 2 + DPML + 0.2 * gap
z_s0 = -d_slab / 2
z_s1 = d_slab / 2
z_mon = C.off_grid(z_s1 + 0.8 * gap, -L / 2, res)     # between grid points
NF = 501
freqs = np.linspace(f_lo, f_hi, NF)
print(f"   slab = plate thickness lambda/(n-1) = {d_slab:.1f} um; band {f_lo*C.C_UM_S/1e9:.0f}-"
      f"{f_hi*C.C_UM_S/1e9:.0f} GHz; {res:.3f} px/um ({PPL_CL:g} px per wavelength in the slab)")
print(f"   eps_static = {eps_st:.4f}; oscillating modes: " +
      ", ".join(f"{fm/1e12:.2f} THz (d_eps {de:.2e})" for fm, de, _ in keep) +
      f";  {len(lor_all) - len(keep)} faster modes folded into eps_static")


def make_sim(kind):
    geom = []
    if kind == "lorentz":
        geom = [mp.Block(size=mp.Vector3(mp.inf, mp.inf, d_slab), center=mp.Vector3(),
                         material=C.meep_medium(C.SPP_MAT, dt_s))]
    elif kind == "loop":
        geom = [mp.Block(size=mp.Vector3(mp.inf, mp.inf, d_slab), center=mp.Vector3(),
                         material=mp.Medium(epsilon=eps_st, D_conductivity=sig_D))]
    src = [mp.Source(mp.GaussianSource(frequency=0.5 * (f_lo + f_hi), fwidth=1.2 * (f_hi - f_lo)),
                     component=mp.Ex, center=mp.Vector3(z=z_src))]
    return mp.Simulation(cell_size=mp.Vector3(0, 0, L), dimensions=1, resolution=res,
                         boundary_layers=[mp.PML(DPML)], geometry=geom, sources=src)


T_RUN = None


def run(kind):
    global T_RUN
    sim = make_sim(kind)
    mon = sim.add_dft_fields([mp.Ex], freqs, center=mp.Vector3(z=z_mon), size=mp.Vector3())
    if kind == "loop":
        sim.init_sim()
        vol = mp.Volume(center=mp.Vector3(), size=mp.Vector3(0, 0, d_slab))
        zz = np.asarray(sim.get_array_metadata(vol=vol)[2])
        dz = float(zz[1] - zz[0])
        npt, nm = len(zz), len(keep)
        Om = np.array([2 * np.pi * fm / C.C_UM_S for fm, _, _ in keep])      # rad per um/c
        Ga = np.array([2 * np.pi * g / C.C_UM_S for _, _, g in keep])
        S = np.array([math.sqrt(de) for _, de, _ in keep])
        y = np.zeros((nm, npt))
        v = np.zeros((nm, npt))
        J = np.zeros(npt)
        dt = sim.fields.dt
        # one point current per slab grid point: current density J -> amplitude J*dz
        srcs = [mp.Source(mp.CustomSource(src_func=(lambda t, i=i: J[i]), end_time=1e30,
                                          center_frequency=f0),
                          component=mp.Ex, center=mp.Vector3(z=float(z)), amplitude=dz)
                for i, z in enumerate(zz)]
        sim.add_source(srcs) if hasattr(sim, "add_source") else sim.change_sources(sim.sources + srcs)

        def step(sim_):
            E = np.asarray(sim_.get_array(vol=vol, component=mp.Ex))
            a = (1 - 0.5 * Ga[:, None] * dt) / (1 + 0.5 * Ga[:, None] * dt)
            b = dt / (1 + 0.5 * Ga[:, None] * dt)
            v[:] = a * v + b * (Om[:, None] ** 2) * (S[:, None] * E[None, :] - y)
            y[:] = y + dt * v
            J[:] = (S[:, None] * v).sum(0)

        t0 = time.time()
        sim.run(step, until=T_RUN)
        print(f"   closed loop: {npt} slab points x {nm} modes, {time.time()-t0:.0f} s")
    else:
        if T_RUN is None:
            sim.run(until_after_sources=mp.stop_when_fields_decayed(50, mp.Ex, mp.Vector3(z=z_mon), 1e-9))
            T_RUN = sim.meep_time() + 20 / (min([g for _, _, g in keep], default=f0 * C.C_UM_S)
                                             / C.C_UM_S)
            sim.run(until=T_RUN - sim.meep_time())
        else:
            sim.run(until=T_RUN)
    return np.array([complex(np.squeeze(sim.get_dft_array(mon, mp.Ex, i))) for i in range(NF)])


# order: vacuum first fixes the run time; the Lorentz run extends it to cover the ringing
E0 = run("vacuum")
T_RUN = None
EB = run("lorentz")
E0 = run("vacuum")
EA = run("loop") if keep else EB
T_A, T_B = EA / E0, EB / E0

# analytic slab, same eps(f) (all modes), reference planes as Meep: T = t e^{-i k d}
k = 2 * np.pi * freqs
n = np.sqrt(C.eps_model(C.SPP_MAT, freqs))
r01 = (1 - n) / (1 + n)
t_slab = (4 * n / (1 + n) ** 2) * np.exp(1j * n * k * d_slab) / (1 - r01 ** 2 * np.exp(2j * n * k * d_slab))
T_C = t_slab * np.exp(-1j * k * d_slab)
i0 = int(np.argmin(abs(freqs - f0)))
wb = freqs <= 3 * f0                                  # working band of the plates
dAB, dBC = np.max(np.abs(T_A - T_B)), np.max(np.abs(T_B - T_C))
dABw, dBCw = np.max(np.abs(T_A - T_B)[wb]), np.max(np.abs(T_B - T_C)[wb])
print(f"   up to 3 f0:  max |T_loop - T_Lorentz| = {dABw:.2e}   max |T_Lorentz - T_analytic| = {dBCw:.2e}")
print(f"   whole band:  max |T_loop - T_Lorentz| = {dAB:.2e}   max |T_Lorentz - T_analytic| = {dBC:.2e}"
      "  (grows with f: grid phase error over the slab)")
fgz = freqs * C.C_UM_S / 1e9
bb = (fgz >= C.F_MIN_GHZ) & (fgz <= C.F_MAX_GHZ)        # the input band of this study
dABb, dBCb = np.max(np.abs(T_A - T_B)[bb]), np.max(np.abs(T_B - T_C)[bb])
print(f"   input band {C.F_MIN_GHZ:g}-{C.F_MAX_GHZ:g} GHz:  max |T_loop - T_Lorentz| = {dABb:.2e}   "
      f"max |T_Lorentz - T_analytic| = {dBCb:.2e}  (the thin-element plates of s06 use T_analytic)")
print(f"   at {C.FREQ_GHZ:g} GHz: |T|^2 loop {abs(T_A[i0])**2:.5f}, Lorentz {abs(T_B[i0])**2:.5f}, "
      f"analytic {abs(T_C[i0])**2:.5f}")
json.dump(dict(f_ghz=(freqs * C.C_UM_S / 1e9).tolist(), d_slab_um=d_slab, res=res,
               max_dT_loop_lorentz=float(dAB), max_dT_lorentz_analytic=float(dBC),
               max_dT_loop_lorentz_3f0=float(dABw), max_dT_lorentz_analytic_3f0=float(dBCw),
               max_dT_loop_lorentz_band=float(dABb), max_dT_lorentz_analytic_band=float(dBCb),
               fingerprint=C.fingerprint("slab"),
               T_loop=[[float(z.real), float(z.imag)] for z in T_A],
               T_lorentz=[[float(z.real), float(z.imag)] for z in T_B],
               T2_f0=[abs(T_A[i0]) ** 2, abs(T_B[i0]) ** 2, abs(T_C[i0]) ** 2],
               modes=[[fm, de, g] for fm, de, g in keep], eps_static=eps_st),
          open(os.path.join(C.D_MAT, "s04_closed_loop.json"), "w"), indent=1)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fg = freqs * C.C_UM_S / 1e9
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
ax[0].plot(fg, np.abs(T_C) ** 2, color="0.2", lw=3, alpha=0.35, label="analytic slab")
ax[0].plot(fg, np.abs(T_B) ** 2, color="#1f5aa6", lw=1.6, label="Meep Lorentz (built-in)")
ax[0].plot(fg, np.abs(T_A) ** 2, "--", color="#c0392b", lw=1.4, label="Meep closed loop (phonons as sources)")
ax[0].axvline(C.FREQ_GHZ, color="0.5", lw=0.8)
for a_ in ax:
    a_.axvspan(C.F_MIN_GHZ, C.F_MAX_GHZ, color="#e8f0ff", zorder=0)
ax[0].set_xlabel("frequency (GHz)"); ax[0].set_ylabel("|T|$^2$")
ax[0].set_title(f"{C.SPP_MAT} slab, d = {d_slab/1e3:.3f} mm (thickest facet; shaded: input band)", fontsize=10)
ax[0].legend(frameon=False, fontsize=8)
ax[1].semilogy(fg, np.abs(T_A - T_B), color="#c0392b", label="|T loop - T Lorentz|")
ax[1].semilogy(fg, np.abs(T_B - T_C), color="#1f5aa6", label="|T Lorentz - T analytic|")
ax[1].set_xlabel("frequency (GHz)"); ax[1].set_ylabel("difference")
ax[1].legend(frameon=False, fontsize=8)
ax[1].set_title("agreement of the three methods", fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(C.D_FIGS, "s04_closed_loop.png"), dpi=110)
print("   wrote outputs/materials/s04_closed_loop.json and outputs/figs/s04_closed_loop.png")
