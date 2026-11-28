#!/usr/bin/env python
"""
s01_qe_inputs.py -- crystal structures and Quantum ESPRESSO inputs for the wall
materials (as s01 of the clinochlore chain).

   pe : orthorhombic polyethylene (Pnam, 2 chains, C4H8 = 12 atoms) -> HDPE spiral plates
   si : diamond silicon (2 atoms)                                  -> Bragg mirror plates

Structures come from formulas (no CIF needed):
   polyethylene: planar zigzag chains along c, C-C = PE_R_CC, period c, so each C sits
                 d/2 = sqrt(r_CC^2 - (c/2)^2)/2 from the chain axis in the zigzag plane;
                 the plane makes PE_PSI_DEG with b; H at r_CH, angle H-C-H in the plane
                 normal to the chain; chain 2 at (a/2, b/2) is the mirror image (x -> -x);
                 cell = experimental (fixed), atoms relaxed by pw.x.
   silicon:      fcc primitive cell of the measured a, atoms at 0 and (1/4,1/4,1/4).
k mesh: n_i = ceil(KDENS / |a_i|).  spglib checks the space group.

Writes outputs/qe/<mat>/{relax.in (pe), scf.in, ph.in, q2r.in, dynmat.in}.
   python s01_qe_inputs.py            all materials
   python s01_qe_inputs.py --scf pe   write scf.in from the relaxed positions (used by s02)
"""
import argparse
import math
import os
import re

import numpy as np

import oam_common as C

ap = argparse.ArgumentParser()
ap.add_argument("--scf", metavar="MAT", help="write scf.in of MAT from relax.out")
args = ap.parse_args()
BOHR_A = 0.529177210903


def build_pe():
    a, b, c = C.PE_CELL_A
    psi = math.radians(C.PE_PSI_DEG)
    hch = math.radians(C.PE_HCH_DEG)
    d = math.sqrt(C.PE_R_CC ** 2 - (c / 2) ** 2)          # lateral C-C offset
    atoms = []
    for (cx, cy, ps) in ((0.0, 0.0, psi), (a / 2, b / 2, -psi)):
        u = np.array([math.sin(ps), math.cos(ps), 0.0])   # in the zigzag plane
        w = np.array([math.cos(ps), -math.sin(ps), 0.0])  # normal to it, in ab
        for s, z in ((+1, 0.25), (-1, 0.75)):
            Cp = np.array([cx, cy, 0.0]) + s * d / 2 * u
            Cp[2] = z * c
            atoms.append(("C", Cp))
            for sg in (+1, -1):
                atoms.append(("H", Cp + C.PE_R_CH * (s * math.cos(hch / 2) * u +
                                                    sg * math.sin(hch / 2) * w)))
    cell = np.diag([a, b, c])
    return cell, [s for s, _ in atoms], np.array([p for _, p in atoms]), C.KDENS_PE, True


def build_si():
    a = C.SI_A
    cell = a / 2 * np.array([[-1, 0, 1], [0, 1, 1], [-1, 1, 0]], float)
    frac = np.array([[0, 0, 0], [0.25, 0.25, 0.25]])
    return cell, ["Si", "Si"], frac @ cell, C.KDENS_SI, False


BUILD = {"pe": build_pe, "si": build_si}


def kmesh(cell, kdens):
    return [max(1, int(math.ceil(kdens / np.linalg.norm(v)))) for v in cell]


def spacegroup(cell, sym, pos):
    try:
        import spglib
    except ImportError:
        return "spglib missing"
    frac = np.linalg.solve(cell.T, pos.T).T % 1.0
    num = [{"H": 1, "C": 6, "Si": 14}[s] for s in sym]
    return spglib.get_spacegroup((cell, frac, num), symprec=1e-3)


def pw_input(mat, calc, cell, sym, pos, kdens, relax):
    species = sorted(set(sym), key=sym.index)
    vdw = f"\n  vdw_corr = '{C.PE_VDW}'" if (mat == "pe" and C.PE_VDW != "none") else ""
    ions = "&ions\n  ion_dynamics = 'bfgs'\n/\n" if calc == "relax" else ""
    k = kmesh(cell, kdens)
    txt = f"""&control
  calculation = '{calc}'
  prefix = '{mat}'
  outdir = './tmp'
  pseudo_dir = '{C.PSEUDO_DIR}'
  tprnfor = .true.
  tstress = .true.
  forc_conv_thr = {C.QE_FORC_CONV:.1e}
  etot_conv_thr = 1.0d-8
  nstep = 200
/
&system
  ibrav = 0
  nat = {len(sym)}
  ntyp = {len(species)}
  ecutwfc = {C.QE_ECUTWFC}
  ecutrho = {C.QE_ECUTRHO}
  occupations = 'fixed'{vdw}
/
&electrons
  conv_thr = {C.QE_CONV_THR if calc == 'scf' else 1e-10:.1e}
  mixing_beta = 0.5
/
{ions}ATOMIC_SPECIES
""" + "".join(f"  {e:2s} {C.MASS_AMU[e]:.4f} {C.PSEUDO[e]}\n" for e in species) + \
        "CELL_PARAMETERS angstrom\n" + \
        "".join(f"  {v[0]:14.9f} {v[1]:14.9f} {v[2]:14.9f}\n" for v in cell) + \
        "ATOMIC_POSITIONS angstrom\n" + \
        "".join(f"  {e:2s} {p[0]:14.9f} {p[1]:14.9f} {p[2]:14.9f}\n" for e, p in zip(sym, pos)) + \
        f"K_POINTS automatic\n  {k[0]} {k[1]} {k[2]} 0 0 0\n"
    return re.sub(r"(\d)e-(\d)", r"\1d-\2", txt)


def write_inputs(mat):
    cell, sym, pos, kdens, relax = BUILD[mat]()
    d = os.path.join(C.D_QE, mat)
    os.makedirs(d, exist_ok=True)
    if relax:
        open(os.path.join(d, "relax.in"), "w").write(pw_input(mat, "relax", cell, sym, pos, kdens, relax))
    else:
        open(os.path.join(d, "scf.in"), "w").write(pw_input(mat, "scf", cell, sym, pos, kdens, relax))
    open(os.path.join(d, "ph.in"), "w").write(f"""{mat} phonons and dielectric response at Gamma
&inputph
  prefix = '{mat}'
  outdir = './tmp'
  fildyn = '{mat}.dyn'
  ldisp = .true.
  nq1 = 1, nq2 = 1, nq3 = 1
  epsil = .true.
  tr2_ph = {C.PH_TR2:.1e}
  alpha_mix(1) = {C.PH_ALPHA_MIX}
  recover = RECOVER
/
""".replace("e-1", "d-1"))
    open(os.path.join(d, "q2r.in"), "w").write(
        f"&input\n  fildyn = '{mat}.dyn'\n  zasr = 'crystal'\n  flfrc = '{mat}.fc'\n/\n")
    open(os.path.join(d, "dynmat.in"), "w").write(
        f"&input\n  fildyn = '{mat}.dyn1'\n  asr = 'crystal'\n  lperm = .true.\n"
        f"  filout = 'dynmat.modes'\n  fileig = 'dynmat.eig'\n/\n")
    k = kmesh(cell, kdens)
    rho = sum(C.MASS_AMU[e] for e in sym) * 1.66053907e-24 / (abs(np.linalg.det(cell)) * 1e-24)
    print(f"   {mat}: {len(sym)} atoms, {spacegroup(cell, sym, pos)}, k mesh {k} "
          f"(KDENS = {kdens:g} A), density {rho:.4f} g/cm^3, "
          f"{'relax atoms in the fixed cell' if relax else 'no free coordinates'}")


def write_scf_from_relax(mat):
    from ase.io import read
    d = os.path.join(C.D_QE, mat)
    cell, sym, pos, kdens, relax = BUILD[mat]()
    if os.path.exists(os.path.join(d, "relax.out")):
        at = read(os.path.join(d, "relax.out"), format="espresso-out", index=-1)
        pos = at.get_positions()
        cell = np.array(at.get_cell())
        print(f"   {mat}: scf.in from the relaxed positions, {spacegroup(cell, sym, pos)}")
    open(os.path.join(d, "scf.in"), "w").write(pw_input(mat, "scf", cell, sym, pos, kdens, relax))


C.ensure_dirs()
if args.scf:
    write_scf_from_relax(args.scf)
else:
    C.banner("s01  structures and QE inputs of the wall materials")
    print(f"   PBE, ecut {C.QE_ECUTWFC:g}/{C.QE_ECUTRHO:g} Ry, pseudopotentials in {C.PSEUDO_DIR}")
    for e, f in C.PSEUDO.items():
        ok = os.path.exists(os.path.join(C.PSEUDO_DIR, f))
        print(f"      {e:2s}: {f}  {'found' if ok else 'MISSING (run s00_setup.sh)'}")
    for mat in C.DFT_OF.values():
        write_inputs(mat)
    print(f"   wrote outputs/qe/<mat>/ (relax.in or scf.in, ph.in, q2r.in, dynmat.in)")
