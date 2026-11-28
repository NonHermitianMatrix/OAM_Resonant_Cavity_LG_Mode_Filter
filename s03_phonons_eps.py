#!/usr/bin/env python
"""
s03_phonons_eps.py -- from DFPT (s02) to the dielectric function of each wall material
(the formulas of s06 in the clinochlore chain).

Per crystal (pe, si):
  force constants C (Ry/bohr^2), Born charges Z*, eps_inf from <mat>.dyn1 (ph.x)
  acoustic sum rule  C' = P C P,  P = 1 - T T^T  (T: rigid translations); charge
  neutrality sum_k Z*_k = 0
  modes        D = C'/sqrt(M_k M_k'),  D e_m = w_m^2 e_m
  mode charge  p_m,a = sum_k,b Z*_k,ab e_m,kb / sqrt(M_k)              [e/sqrt(amu)]
  strength     deps_m = e^2 p_m p_m^T / (eps0 V amu w_m^2)             (3x3)
  eps(f)       = eps_inf + sum_m deps_m f_m^2 / (f_m^2 - f^2 - i f gamma)
  checks: frequencies vs dynmat.x and Phonopy (q2r force constants), static eps vs dynmat.x
Wall materials (isotropic):
  hdpe  = polyethylene crystal, orientation average (trace/3), then the HDPE density by
          Lorentz-Lorenz: (eps-1)/(eps+2) = (rho_HDPE/rho_cryst)(eps_c-1)/(eps_c+2),
          d_eps_m scaled by (rho_HDPE/rho_cryst)((eps_H+2)/(eps_c+2))^2; gamma = GAMMA_THZ_PE
  si_hr = silicon (no IR-active phonons), plus free-carrier loss of the HR wafer:
          tan d = sigma/(2 pi f0 eps0 eps_inf), sigma = 1/rho
Output: outputs/materials/{hdpe,si_hr}.json (+ crystal data), outputs/figs/s03_eps.png
"""
import json
import math
import os
import re
import warnings

import numpy as np

import oam_common as C

AMU_RY = 911.44424310865645          # amu in Rydberg mass units (2 m_e)
RY_TO_CM = 109737.31568160           # Ry -> cm^-1
BOHR_M = 0.529177210903e-10
E_CHARGE = 1.602176634e-19
AMU_KG = 1.66053906660e-27
EPS0 = 8.8541878128e-12
C_CM = 2.99792458e10


def parse_dyn(path):
    """QE dynamical-matrix file at q = 0 (with epsil = .true.)."""
    L = open(path).read().splitlines()
    head = L[2].split()
    ntyp, nat, ibrav = int(head[0]), int(head[1]), int(head[2])
    alat = float(head[3])
    i = 3
    if ibrav == 0:
        i += 1                                   # "Basis vectors"
        at = np.array([[float(x) for x in L[i + j].split()] for j in range(3)])
        i += 3
    else:
        raise SystemExit("parse_dyn: write the QE inputs with ibrav = 0 (s01 does)")
    mass_ry, label = {}, {}
    for _ in range(ntyp):
        m = re.match(r"\s*(\d+)\s+'([^']*)'\s+([-\d.EeDd+]+)", L[i])
        mass_ry[int(m.group(1))] = float(m.group(3).replace("D", "E"))
        label[int(m.group(1))] = m.group(2).strip()
        i += 1
    ityp, tau = [], []
    for _ in range(nat):
        t = L[i].split()
        ityp.append(int(t[1]))
        tau.append([float(x) for x in t[2:5]])
        i += 1
    while "Dynamical" not in L[i]:
        i += 1
    i += 1
    while not re.match(r"\s*\d+\s+\d+\s*$", L[i]):
        i += 1
    phi = np.zeros((3 * nat, 3 * nat))
    for _ in range(nat * nat):
        a, b = (int(x) - 1 for x in L[i].split())
        for r in range(3):
            v = [float(x) for x in L[i + 1 + r].split()]
            phi[3 * a + r, 3 * b:3 * b + 3] = v[0::2]
        i += 4
    txt = "\n".join(L)
    eps = None
    m = re.search(r"Dielectric Tensor:\s*\n\s*\n?((?:\s*[-\d.Ee+]+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s*\n){3})", txt)
    if m:
        eps = np.array([[float(x) for x in r.split()] for r in m.group(1).strip().splitlines()])
    Z = None
    k = txt.find("Effective Charges E-U")
    if k >= 0:
        blk = txt[k:].splitlines()[1:]
        Z = np.zeros((nat, 3, 3))
        j = 0
        for s in range(nat):
            while "atom #" not in blk[j]:
                j += 1
            for r in range(3):
                Z[s, r] = [float(x) for x in blk[j + 1 + r].split()]
            j += 4
    vol_bohr3 = abs(np.linalg.det(at)) * alat ** 3
    masses = np.array([mass_ry[t] / AMU_RY for t in ityp])
    return dict(nat=nat, phi=phi, eps=eps, Z=Z, masses=masses,
                symbols=[label[t] for t in ityp], vol_bohr3=vol_bohr3, alat=alat, at=at)


def asr_projector(nat):
    T = np.zeros((3 * nat, 3))
    for a in range(3):
        T[a::3, a] = 1.0 / math.sqrt(nat)
    return np.eye(3 * nat) - T @ T.T


def modes(dyn):
    nat, m = dyn["nat"], dyn["masses"]
    mm = np.repeat(m, 3)
    raw = 0.5 * (dyn["phi"] + dyn["phi"].T)
    w2r = np.linalg.eigvalsh(raw / np.sqrt(np.outer(mm, mm)) / AMU_RY)
    raw_cm = np.sign(w2r) * np.sqrt(np.abs(w2r)) * RY_TO_CM
    P = asr_projector(nat)
    D = P @ raw @ P
    w2, ev = np.linalg.eigh(D / np.sqrt(np.outer(mm, mm)) / AMU_RY)
    f_cm = np.sign(w2) * np.sqrt(np.abs(w2)) * RY_TO_CM
    Z = dyn["Z"] if dyn["Z"] is not None else np.zeros((nat, 3, 3))
    Z = Z - Z.mean(axis=0, keepdims=True)
    acoustic = np.zeros(len(f_cm), bool)
    acoustic[np.argsort(np.abs(f_cm))[:3]] = True
    unstable = (f_cm < -1.0) & ~acoustic
    vol = dyn["vol_bohr3"] * BOHR_M ** 3
    p = np.zeros((len(f_cm), 3))
    deps = np.zeros((len(f_cm), 3, 3))
    for n in range(len(f_cm)):
        e = ev[:, n].reshape(nat, 3) / np.sqrt(m)[:, None]
        p[n] = np.einsum("kab,kb->a", Z, e)
        if acoustic[n] or unstable[n] or f_cm[n] <= 0:
            continue
        w = 2 * math.pi * C_CM * f_cm[n]
        deps[n] = E_CHARGE ** 2 * np.outer(p[n], p[n]) / (EPS0 * vol * AMU_KG * w * w)
    return dict(f_cm=f_cm, raw_cm=np.sort(raw_cm), p=p, deps=deps, Z=Z, acoustic=acoustic,
                unstable=unstable, vol_m3=vol)


def dynmat_check(path, mine):
    """Compare with dynmat.x (asr = crystal, lperm): optical frequencies and static eps."""
    if not os.path.exists(path):
        return "dynmat.out missing", None
    txt = open(path).read()
    rows = re.findall(r"^\s*\d+\s+(-?[\d.]+)\s+(-?[\d.]+)\s+[-\d.]+", txt.split("# mode")[-1], re.M)
    f_dm = np.sort([float(r[0]) for r in rows])
    msg = "dynmat.x frequencies not found"
    if len(f_dm) == len(mine["f_cm"]):
        opt = ~mine["acoustic"][np.argsort(mine["f_cm"])]
        d = np.abs(np.sort(mine["f_cm"]) - f_dm)[opt].max()
        msg = f"dynmat.x vs s03: max |d f| = {d:.3f} cm^-1 (optical modes)"
    eps0_dm = None
    m = re.search(r"with zone-center polar mode contributions\s*\n((?:\s*[-\d.Ee+]+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s*\n){3})", txt)
    if m:
        eps0_dm = np.array([[float(x) for x in r.split()] for r in m.group(1).strip().splitlines()])
    return msg, eps0_dm


def phonopy_check(mat, d, mine):
    try:
        import phonopy
        from phonopy.interface.qe import read_pwscf, PH_Q2R
    except Exception as e:                               # noqa: BLE001
        return f"Phonopy not available here ({e})"
    try:
        cell, _ = read_pwscf(os.path.join(d, "scf.in"))
        q2r = PH_Q2R(os.path.join(d, f"{mat}.fc"))
        q2r.run(cell)
        try:
            ph = phonopy.Phonopy(q2r.primitive, supercell_matrix=q2r.dimension,
                                 primitive_matrix="P", calculator="qe")
        except TypeError:
            ph = phonopy.Phonopy(q2r.primitive, supercell_matrix=q2r.dimension, calculator="qe")
        ph.force_constants = q2r.fc
        ph.symmetrize_force_constants()
        ph.run_qpoints([[0, 0, 0]])
        qp = getattr(ph, "qpoints", None)
        fr = qp.frequencies if hasattr(qp, "frequencies") else ph.get_qpoints_dict()["frequencies"]
        f_ph = np.sort(np.array(fr[0]) * 33.35641)  # THz -> cm^-1
        opt = ~mine["acoustic"][np.argsort(mine["f_cm"])]
        dm = np.abs(f_ph - np.sort(mine["f_cm"]))[opt].max()
        try:
            ph.save(os.path.join(d, "phonopy_params.yaml"), settings={"force_constants": True})
        except TypeError:
            ph.save(os.path.join(d, "phonopy_params.yaml"))
        return f"Phonopy (q2r force constants) vs s03: max |d f| = {dm:.3f} cm^-1 (optical modes)"
    except Exception as e:                               # noqa: BLE001
        return f"Phonopy check failed: {e}"


def eps_of_f(f_hz, eps_inf, lor):
    e = np.full(np.shape(f_hz), eps_inf, complex)
    for (fm, de, g) in lor:
        e = e + de * fm ** 2 / (fm ** 2 - f_hz ** 2 - 1j * f_hz * g)
    return e


warnings.filterwarnings("ignore")
C.ensure_dirs()
C.banner("s03  phonons, Born charges and eps(f) of the wall materials (DFPT -> Lorentz model)")
f0 = C.FREQ_GHZ * 1e9
results = {}
missing = []
for wall, mat in C.DFT_OF.items():
    d = os.path.join(C.D_QE, mat)
    if not os.path.exists(os.path.join(d, f"{mat}.dyn1")):
        print(f"\n   {mat}: outputs/qe/{mat}/{mat}.dyn1 missing -- run s02 for '{mat}'")
        missing.append(mat)
        continue
    dyn = parse_dyn(os.path.join(d, f"{mat}.dyn1"))
    r = modes(dyn)
    nat = dyn["nat"]
    rho_c = dyn["masses"].sum() * AMU_KG * 1e3 / (r["vol_m3"] * 1e6)       # g/cm^3
    print(f"\n   {mat} ({wall}): {nat} atoms, V = {r['vol_m3']*1e30:.2f} A^3, density {rho_c:.4f} g/cm^3")
    print(f"      eps_inf (DFPT) diag = {np.round(np.diag(dyn['eps']), 4)}")
    print(f"      raw lowest frequencies (no sum rule): {np.round(r['raw_cm'][:4], 2)} cm^-1")
    nun = int(r["unstable"].sum())
    if nun:
        iu = np.where(r["unstable"])[0]
        ir_u = [bool(np.linalg.norm(r["p"][n]) > 1e-3) for n in iu]
        print(f"      unstable modes after the sum rule: {nun} at "
              + ", ".join(f"{r['f_cm'][n]:.1f} cm^-1 ({'IR-active' if a else 'IR-inactive'})"
                          for n, a in zip(iu, ir_u))
              + ("  <-- IR-active: it is left out of eps(f); tighten the relax "
                 "(OAM_QE_FORC_CONV) or raise OAM_KDENS_*" if any(ir_u) else
                 "  (does not enter eps(f); soft lattice mode -- tighter OAM_QE_FORC_CONV / "
                 "higher OAM_KDENS_* / OAM_QE_ECUTWFC move it to > 0)"))
    else:
        print("      unstable modes after the sum rule: 0")
    msg, eps0_dm = dynmat_check(os.path.join(d, "dynmat.out"), r)
    print(f"      {msg}")
    print(f"      {phonopy_check(mat, d, r)}")
    eps_static = dyn["eps"] + r["deps"].sum(0)
    if eps0_dm is not None:
        print(f"      static eps: s03 {np.round(np.diag(eps_static), 4)}  dynmat.x {np.round(np.diag(eps0_dm), 4)}")

    ir = [n for n in range(3 * nat) if np.trace(r["deps"][n]) > 1e-7]
    print(f"      IR-active modes (trace d_eps > 1e-7): {len(ir)}")
    for n in ir:
        print(f"         {r['f_cm'][n]:8.1f} cm^-1 = {r['f_cm'][n]*C_CM/1e12:7.3f} THz   "
              f"|p| = {np.linalg.norm(r['p'][n]):.4f} e/sqrt(amu)   d_eps diag = "
              f"{np.round(np.diag(r['deps'][n]), 5)}")

    # ---------------------------------------------------------- isotropic wall material
    e_c = float(np.trace(dyn["eps"]) / 3)
    lor_c = [(r["f_cm"][n] * C_CM, float(np.trace(r["deps"][n]) / 3)) for n in ir]
    if wall == "hdpe":
        fr = C.RHO_HDPE / rho_c
        K = fr * (e_c - 1) / (e_c + 2)
        e_w = (1 + 2 * K) / (1 - K)
        scale = fr * ((e_w + 2) / (e_c + 2)) ** 2
        g = C.GAMMA_THZ_PE * 1e12
        lor = [(fm, de * scale, g) for fm, de in lor_c]
        tan_d = 0.0
        sigma = 0.0
        ref = (f"DFT (PBE+{C.PE_VDW}) polyethylene crystal, DFPT at Gamma; orientation average; "
               f"Lorentz-Lorenz to rho = {C.RHO_HDPE} g/cm^3; gamma = {C.GAMMA_THZ_PE} THz (applied)")
        print(f"      HDPE: rho {C.RHO_HDPE}/{rho_c:.3f} -> eps_inf {e_c:.4f} (crystal avg) -> {e_w:.4f}; "
              f"d_eps x {scale:.3f}; gamma {C.GAMMA_THZ_PE} THz")
    else:
        e_w = e_c
        lor = [(fm, de, C.GAMMA_THZ_PE * 1e12) for fm, de in lor_c]
        sigma = 1.0 / (C.RHO_SI_OHMCM * 1e-2)                         # S/m
        tan_d = sigma / (2 * math.pi * f0 * EPS0 * e_w)
        ref = (f"DFT (PBE) silicon, DFPT at Gamma; free-carrier loss of rho = "
               f"{C.RHO_SI_OHMCM:g} Ohm cm: tan d = sigma/(2 pi f0 eps0 eps) = {tan_d:.2e}")
        print(f"      Si: eps_inf {e_w:.4f}; free carriers rho = {C.RHO_SI_OHMCM:g} Ohm cm -> "
              f"tan d = {tan_d:.2e} at {C.FREQ_GHZ:g} GHz")
    e0 = eps_of_f(np.array([f0]), e_w, lor)[0] * (1 + 1j * tan_d)
    n0 = np.sqrt(e0)
    tab = C.TABLE.get(wall, {}).get("eps_inf")
    print(f"      at {C.FREQ_GHZ:g} GHz: eps = {e0.real:.4f} + {e0.imag:.2e}i, n = {n0.real:.4f}, "
          f"alpha = {4*math.pi*n0.imag*f0/C.C_SI/100:.3e} /cm"
          + (f"   (measured n = {math.sqrt(tab):.4f}: DFT {100*(n0.real/math.sqrt(tab)-1):+.1f} %;"
             f" OAM_EPS_INF_FROM=exp uses the measured n)" if tab else ""))
    out = dict(name=wall, crystal=mat, eps_inf=e_w, tan_d=tan_d, sigma_S_m=sigma, f0_ghz=C.FREQ_GHZ,
               fingerprint=C.fingerprint("materials"),
               lorentz=[[fm, de, g, f"{fm/C_CM:.1f} cm-1"] for fm, de, g in lor], ref=ref,
               n_f0=[n0.real, n0.imag],
               crystal_data=dict(eps_inf_tensor=dyn["eps"].tolist(), rho_g_cm3=rho_c,
                                 freq_cm=r["f_cm"].tolist(),
                                 deps_diag=[np.diag(x).tolist() for x in r["deps"]],
                                 p=r["p"].tolist(), Z=r["Z"].tolist(),
                                 eps_static_tensor=eps_static.tolist(),
                                 unstable=int(nun)))
    with open(os.path.join(C.D_MAT, f"{wall}.json"), "w") as f:
        json.dump(out, f, indent=1)
    results[wall] = (e_w, lor, tan_d, r)

# ----------------------------------------------------------------------------- figure
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, len(results), figsize=(6.5 * len(results), 4.6))
ax = np.atleast_1d(ax)
fs = np.logspace(np.log10(0.05e12), np.log10(120e12), 6000)
for a, (wall, (e_w, lor, tan_d, r)) in zip(ax, results.items()):
    e = eps_of_f(fs, e_w, lor) * (1 + 1j * tan_d * f0 / fs)
    a.semilogx(fs / 1e12, e.real, color="#1f5aa6", label="eps'")
    a2 = a.twinx()
    a2.loglog(fs / 1e12, np.maximum(e.imag, 1e-8), color="#c0392b", label="eps''")
    a.axvline(f0 / 1e12, color="0.4", ls="--", lw=1)
    a.text(f0 / 1e12, a.get_ylim()[0], f"  {C.FREQ_GHZ:g} GHz", fontsize=8, va="bottom")
    a.set_xlabel("frequency (THz)"); a.set_ylabel("eps'", color="#1f5aa6")
    a2.set_ylabel("eps''", color="#c0392b")
    a.set_title(f"{wall} from DFPT: eps_inf = {e_w:.3f}, {len(lor)} IR modes", fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(C.D_FIGS, "s03_eps.png"), dpi=110)
print("\n   wrote outputs/materials/<wall>.json and outputs/figs/s03_eps.png")
if missing:
    raise SystemExit(f"missing DFPT results for {missing}")
