#!/usr/bin/env python
"""
oam_common.py -- parameters, formulas and tools shared by all pipeline steps
(broadband -> narrowband conversion: a beam with a flat spectrum from F_MIN to F_MAX goes
through spiral phase plates (SPPs) designed at FREQ_GHZ, the l = 0..5 beams are merged, and
the merged beam goes through a Gouy-phase Fabry-Perot cavity that is resonant at FREQ_GHZ
for the mode order N = 2p + |l|, set in turn to N = 0..5).

    s00  setup    : conda (QE + Meep), Slurm, pseudopotentials, config.sh;
                    s00_reuse.py: finds QE/Phonopy/Meep results of earlier runs and reuses them
    s01  QE inputs: polyethylene (HDPE, the plates) and silicon (the mirrors)
    s02  QE       : pw.x relax/scf, ph.x DFPT at Gamma, q2r.x, dynmat.x
    s03  Phonopy  : modes, Born charges, mode dipoles, d_eps_m -> eps(f) of the walls
    s04  Meep 1D  : HDPE slab of plate thickness, light drives the DFT phonons (check),
                    transmission over the whole band
    s05  Meep 1D  : Bragg mirror r(f), t(f) over the whole band (+ TMM check)
    s06  input    : Gaussian source -> 6 arms -> SPP l = 0..5 (staircase, HDPE n(f) and
                    Fresnel/etalon from the slab transmission) -> combiner; content of the
                    merged beam in every cavity mode LG_{p,m}, for every frequency
    s07  design   : at FREQ_GHZ: Gouy phase, R, D, aperture (sized at F_MIN), lens L1,
                    cavity lengths of the settings N = 0..5
    s08  spectra  : round trip of every cavity mode (exact Hankel propagation, spherical
                    mirrors, apertures) over the band -> transmitted power spectrum of
                    every setting on a grid that resolves every resonance
    s09  check    : full 2D Fourier optics + Fox-Li round trips at check frequencies vs s08
    s10  figures  : input and output spectra, zooms, conversion numbers, tables

PARAMETER RULE
    Only the PRIMARY INPUTS below are numbers. Every length, size and count in the
    pipeline is computed from them with the formulas in DERIVED QUANTITIES (here) and in
    the cavity/lens formulas (used by s07). Each input can be set without editing code:
    export OAM_<NAME>=value (config.sh).

FREQUENCIES
    FREQ_GHZ is the DESIGN frequency (SPP thickness, mirror layers, cavity resonance).
    The optics helpers (Grid, lg_mode, mirror_phase, ...) work at the WORKING frequency,
    set with use_frequency(f) / at_frequency(f); it starts at FREQ_GHZ.

UNITS
    Meep steps: um, Meep frequency f = 1/lambda[um].
    Fourier steps: mm; fields are complex phasors, E(t) = Re[E e^{-iwt}] (the Meep DFT
    convention); beams travel along +z. Spectra: W/GHz for a total input power P_IN_W.
"""
import contextlib
import json
import math
import os
import re

import numpy as np

# =============================================================================
# PATHS
# =============================================================================
ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "outputs")
D_MIRROR = os.path.join(OUT, "mirror")
D_INPUTS = os.path.join(OUT, "inputs")
D_DESIGN = os.path.join(OUT, "design")
D_FIELDS = os.path.join(OUT, "fields")
D_SPEC = os.path.join(OUT, "spectra")
D_FIGS = os.path.join(OUT, "figs")
D_QE = os.path.join(OUT, "qe")
D_MAT = os.path.join(OUT, "materials")
PSEUDO_DIR = os.environ.get("OAM_PSEUDO_DIR", os.path.join(ROOT, "inputs", "pseudo"))
DESIGN_JSON = os.path.join(D_DESIGN, "design.json")
MIRROR_JSON = os.path.join(D_MIRROR, "mirror_rt.json")
MIRROR_NPZ = os.path.join(D_MIRROR, "mirror_bb.npz")
INPUT_NPZ = os.path.join(D_INPUTS, "input_modes.npz")


def ensure_dirs():
    for d in (OUT, D_MIRROR, D_INPUTS, D_DESIGN, D_FIELDS, D_SPEC, D_FIGS, D_QE, D_MAT):
        os.makedirs(d, exist_ok=True)


def knob(name, default, cast=float):
    v = os.environ.get("OAM_" + name)
    if v is None or v.strip() == "":
        return default
    if cast is bool:
        return v.strip().lower() in ("1", "true", "yes", "on")
    return cast(v)


def knob_list(name, default, cast=float):
    v = os.environ.get("OAM_" + name)
    if v is None or v.strip() == "":
        return list(default)
    return [cast(s) for s in v.replace(";", ",").split(",") if s.strip()]


# =============================================================================
# PRIMARY INPUTS
# =============================================================================
# --- light: flat (white) spectrum from F_MIN to F_MAX ----------------------------
FREQ_GHZ = knob("FREQ_GHZ", 276.0)        # design frequency of the SPPs and of the cavity
F_MIN_GHZ = knob("F_MIN_GHZ", 150.0)      # input band: equal power per GHz from F_MIN ...
F_MAX_GHZ = knob("F_MAX_GHZ", 500.0)      # ... to F_MAX
P_IN_W = knob("P_IN_W", 1.0)              # total source power (results scale linearly)
# --- arms: one Gaussian source, split into one arm per l, an SPP of charge l in each ---
L_ARMS = knob_list("L_ARMS", list(range(6)), int)   # l = 0 (no plate), 1, ..., 5
ARM_FIT = os.environ.get("OAM_ARM_FIT", "opt")      # opt: arm l waist = w_b sqrt(l+1) (most
                                                    # LG(0,l)); same: every arm = source waist
W0_RULE = os.environ.get("OAM_W0_RULE", "fixed")    # fixed: waists the same at every f;
                                                    # zr: Rayleigh range the same (w ~ sqrt(lambda))
COMBINER = os.environ.get("OAM_COMBINER", "splitter")   # splitter: symmetric beam-splitter
                                                    # 6-port (lossless, keeps all interference);
                                                    # ideal: lossless multiplexer of the design modes
ARM_PHASE = os.environ.get("OAM_ARM_PHASE", "zero")  # relative phase of the arms: zero, random
ARM_SEED = knob("ARM_SEED", 1, int)
POL_DEG = knob("POL_DEG", 0.0)              # direction of the in-plane E (x = 0)
R_SPP_MM = knob("R_SPP_MM", 25.4)           # 2 inch plates (hard aperture of each arm); with 1 inch
                                            # plates the l = 0 arm is squeezed to ~2 lambda (s11)
K_SIGMA = knob("K_SIGMA", 1.0 / 3.0)        # largest arm: sigma = K_SIGMA R_SPP, w = sqrt2 sigma
SPP_MAT = os.environ.get("OAM_SPP_MAT", "hdpe")
N_STEPS = knob("N_STEPS", 18, int)          # facets per 2 pi of the staircase
SPP_WRAP = knob("SPP_WRAP", True, bool)     # 2 pi wrapped (l ramps of lambda/(n-1))
SPP_BASE_UM = knob("SPP_BASE_UM", 0.0)      # flat base under the steps (all arms with plates)
# --- cavity: resonant at FREQ_GHZ for N = 2p + |l| = each of N_SET ----------------
N_SET = knob_list("N_SET", list(range(6)), int)     # cavity settings (one spectrum each)
SET_RULE = os.environ.get("OAM_SET_RULE", "p0")     # length of setting N: p0 = LG(0,N) exactly
                                                    # resonant at FREQ_GHZ; group = most power of N
GOUY_QUADRANT = os.environ.get("OAM_GOUY_QUADRANT", "lower")  # paper: R < D < 2R
W0C_MM = knob("W0C_MM", math.sqrt(2.0) * 12.7 / 3)  # cavity waist (5.99 mm, as in the earlier runs)
K_W0C = knob("K_W0C", 1.0)               # cavity waist = K_W0C * W0C_MM
K_WM = knob("K_WM", 2.5)                 # largest mirror spot / waist: w_m <= K_WM w0c
G_MIN = knob("G_MIN", 0.05)              # keep |g| >= G_MIN (away from the confocal point)
K_LEAK_TOL = knob("K_LEAK_TOL", 0.05)    # Gouy choice: within 5 % of the best leak, smallest mirrors
N_BASINS = knob("N_BASINS", 8, int)      # Gouy choice: basins re-checked with simulated round trips
AP_LOSS = knob("AP_LOSS", 1e-4)          # clipping of the widest mode of order <= N_AP ...
N_AP = knob("N_AP", -1, int)             # ... (-1: max N_SET) ...
AP_AT = os.environ.get("OAM_AP_AT", "fmin")   # ... at F_MIN (fmin) or at FREQ_GHZ (f0)
MIRROR_HIGH = os.environ.get("OAM_MIRROR_HIGH", "si_hr")
MIRROR_LOW = os.environ.get("OAM_MIRROR_LOW", "vacuum")
MIRROR_NH = knob("MIRROR_NH", 2, int)            # high-index plates: (H L)^(NH-1) H
MIRROR_ORDER_H = knob("MIRROR_ORDER_H", 3, int)  # d_H = ORDER_H * lambda0/(4 n_H)
MIRROR_ORDER_L = knob("MIRROR_ORDER_L", 1, int)  # d_L = ORDER_L * lambda0/(4 n_L)
MIRROR_FROM = os.environ.get("OAM_MIRROR_FROM", "meep")   # r(f), t(f) used by s08: meep or tmm
# --- wall materials from first principles (QE + Phonopy) ------------------------
MAT_SOURCE = os.environ.get("OAM_MAT_SOURCE", "dft")   # "dft" or "table"
EPS_INF_FROM = os.environ.get("OAM_EPS_INF_FROM", "dft")  # "dft", or "exp": measured n at f0
QE_ECUTWFC = knob("QE_ECUTWFC", 45.0)       # Ry (GBRV / pslibrary ultrasoft)
QE_ECUTRHO = knob("QE_ECUTRHO", 360.0)      # Ry
QE_CONV_THR = knob("QE_CONV_THR", 1e-12)    # scf threshold for DFPT
QE_FORC_CONV = knob("QE_FORC_CONV", 1e-4)   # Ry/bohr
PH_TR2 = knob("PH_TR2", 1e-16)
PH_ALPHA_MIX = knob("PH_ALPHA_MIX", 0.3)
PE_CELL_A = knob_list("PE_CELL_A", [7.417, 4.945, 2.547])  # A, room temperature (Swan 1962)
PE_PSI_DEG = knob("PE_PSI_DEG", 42.0)
PE_R_CC = knob("PE_R_CC", 1.53)
PE_R_CH = knob("PE_R_CH", 1.09)
PE_HCH_DEG = knob("PE_HCH_DEG", 107.0)
PE_VDW = os.environ.get("OAM_PE_VDW", "grimme-d2")
KDENS_PE = knob("KDENS_PE", 20.0)
GAMMA_THZ_PE = knob("GAMMA_THZ_PE", 0.2)    # applied phonon damping (not from harmonic DFT)
RHO_HDPE = knob("RHO_HDPE", 0.95)           # g/cm^3
SI_A = knob("SI_A", 5.431)
KDENS_SI = knob("KDENS_SI", 45.0)
RHO_SI_OHMCM = knob("RHO_SI_OHMCM", 1e4)    # HR-Si resistivity -> free-carrier loss
PSEUDO = {"C": os.environ.get("OAM_PSEUDO_C", "c_pbe_v1.2.uspp.F.UPF"),
          "H": os.environ.get("OAM_PSEUDO_H", "h_pbe_v1.4.uspp.F.UPF"),
          "Si": os.environ.get("OAM_PSEUDO_SI", "si_pbe_v1.uspp.F.UPF")}
MASS_AMU = {"C": 12.011, "H": 1.008, "Si": 28.0855}
DFT_OF = {"hdpe": "pe", "si_hr": "si"}
K_STAB = knob("K_STAB", 1.0)    # Meep keeps a Lorentz mode only if 2 pi f_m dt < K_STAB
# --- free-space layout, in natural units of the beams ---------------------------
K_COMB = knob("K_COMB", 0.5)      # SPP -> combiner = K_COMB * z_R(basis)
K_LM = knob("K_LM", 0.3)          # L1 -> M1 distance = K_LM * D
K_GAP = knob("K_GAP", 15.0)       # smallest gap between elements = K_GAP * lambda0
K_OUT = knob("K_OUT", 2.0)        # M2 -> detector = K_OUT * z_R(cavity)
LENS_MODEL = os.environ.get("OAM_LENS_MODEL", "paraxial")   # L1: paraxial or ideal
# --- numerics ----------------------------------------------------------------------
M_MAX = knob("M_MAX", 16, int)       # azimuthal orders kept: m = -M_MAX .. M_MAX
P_MAX_IN = knob("P_MAX_IN", 40, int)  # radial orders kept: p = 0 .. P_MAX_IN
P_FLOOR = knob("P_FLOOR", 1e-7)      # modes below this share of the source (at every f) are dropped
DF_MED_GHZ = knob("DF_MED_GHZ", 1.0)     # s06 input content: grid step
DF_ANCHOR_GHZ = knob("DF_ANCHOR_GHZ", 2.0)  # s08 round trips: grid step (smooth, interpolated)
PTS_FWHM = knob("PTS_FWHM", 10)          # s08 fine grid: points per narrowest resonance width
DF_FINE_MHZ = knob("DF_FINE_MHZ", 0.0)   # > 0: fixed fine step instead
DF_CARRIER_GHZ = knob("DF_CARRIER_GHZ", 10.0)  # s08 Fox-Li runs: one per carrier, every 10 GHz
                                                # (one at FREQ_GHZ); each covers +-DF/2 by FFT
ZOOM_GHZ = knob("ZOOM_GHZ", 1.0)         # full-resolution spectra by mode kept within +-ZOOM of f0
BIN_GHZ = knob("BIN_GHZ", 0.05)          # spectra by mode order, binned (power per bin)
INPUT_CORR = knob("INPUT_CORR", True, bool)   # inside a window, scale each mode by its input
                                              # power at f / at the carrier (s06 continuous)
RES1D_PPL = knob("RES1D_PPL", 2200)  # 1D Meep: pixels per vacuum wavelength at FREQ_GHZ
DX_LAM = knob("DX_LAM", 0.4)        # Fourier grid step / lambda
K_WIN = knob("K_WIN", 2.2)          # Fourier window / largest beam diameter
K_RMAX = knob("K_RMAX", 2.5)        # Hankel window / mirror radius
OVS_HANKEL = knob("OVS_HANKEL", 1.4)  # Hankel points per (k r_max / pi)
RT_TOL = knob("RT_TOL", 1e-10)      # stop Fox-Li when circulating power < tol
N_THREADS = knob("N_THREADS", int(os.environ.get("SLURM_CPUS_PER_TASK",
                                                 os.cpu_count() or 1)), int)

# =============================================================================
# DERIVED QUANTITIES (formulas)
# =============================================================================
C_SI = 2.99792458e8
C_UM_S = C_SI * 1e6
EPS0_SI = 8.8541878128e-12
LAM0_UM = C_UM_S / (FREQ_GHZ * 1e9)           # design wavelength lambda0 = c / f0
LAM0_MM = LAM0_UM * 1e-3
F0_MEEP = 1.0 / LAM0_UM                        # Meep frequency of f0, a = 1 um
K00_MM = 2.0 * np.pi / LAM0_MM
# working frequency (use_frequency); starts at the design frequency
F_WORK_GHZ = FREQ_GHZ
LAM_UM, LAM_MM, K0_MM = LAM0_UM, LAM0_MM, K00_MM
P_SRC_W = P_IN_W
S_IN_W_GHZ = P_IN_W / (F_MAX_GHZ - F_MIN_GHZ)  # flat input spectral density
N_AP_EFF = max(N_SET) if N_AP < 0 else N_AP
MODES = [(p, N - 2 * p) for N in range(N_AP_EFF + 1) for p in range(N // 2 + 1)]  # aperture set
L_MAX = max(L_ARMS)
N_ARMS = len(L_ARMS)
POL_VEC = (math.cos(math.radians(POL_DEG)), math.sin(math.radians(POL_DEG)))
R_SPP_UM = R_SPP_MM * 1e3
SIGMA_MM = K_SIGMA * R_SPP_MM                  # E ~ exp(-r^2 / 2 sigma^2) of the largest arm
W_ARM_MAX_MM = math.sqrt(2.0) * SIGMA_MM       # 1/e^2 intensity radius of the largest arm
# basis at the plate plane (= cavity basis imaged back by L1): waist w_b, flat
#   opt : arm l has w_l = w_b sqrt(l+1) (best LG(0,l) share of a Gaussian through an l plate),
#         the largest arm has W_ARM_MAX -> w_b = W_ARM_MAX / sqrt(L_MAX+1)
#   same: every arm has W_ARM_MAX, w_b = W_ARM_MAX
W_B0_MM = W_ARM_MAX_MM / math.sqrt(L_MAX + 1) if ARM_FIT == "opt" else W_ARM_MAX_MM
ZR_B_MM = math.pi * W_B0_MM ** 2 / LAM0_MM     # Rayleigh range of the basis (all f)
W0_SRC_MM = W_B0_MM                            # (name used by the shared helpers)
ZR_SRC_MM = ZR_B_MM
RES_1D = RES1D_PPL / LAM0_UM
NTH = int(2 ** math.ceil(math.log2(8 * (M_MAX + 4))))   # azimuthal samples of the 2D analysis
P_REC = list(range(P_MAX_IN + 1))
L_REC_MIN, L_REC_MAX = -M_MAX, M_MAX


def arm_waist_mm(l, f_ghz=None):
    """1/e^2 waist of the Gaussian of arm l at the plate (its waist plane), at f.
    W0_RULE=fixed: the same at every f; zr: w ~ sqrt(lambda) (same Rayleigh range)."""
    w = W_B0_MM * math.sqrt(abs(l) + 1) if ARM_FIT == "opt" else W_ARM_MAX_MM
    if W0_RULE == "zr" and f_ghz is not None:
        w *= math.sqrt(FREQ_GHZ / f_ghz)
    return w


def basis_waist_mm(f_ghz):
    """Waist of the plate-plane basis at f: the cavity eigenbasis imaged back through L1 has
    the frequency-independent q = i z_Rb (ABCD optics), so w_b(f) = sqrt(lambda z_Rb / pi)."""
    return math.sqrt(C_SI * 1e3 / (f_ghz * 1e9) * ZR_B_MM / math.pi)


def use_frequency(f_ghz):
    """Set the working frequency of the optics helpers (Grid, lg_mode, mirror_phase,
    lens_phase, q_to_wR, ...). The design (FREQ_GHZ, F0_MEEP) and materials do not change."""
    global F_WORK_GHZ, LAM_UM, LAM_MM, K0_MM
    F_WORK_GHZ = float(f_ghz)
    LAM_UM = C_UM_S / (F_WORK_GHZ * 1e9)
    LAM_MM = LAM_UM * 1e-3
    K0_MM = 2.0 * np.pi / LAM_MM


@contextlib.contextmanager
def at_frequency(f_ghz):
    old = F_WORK_GHZ
    use_frequency(f_ghz)
    try:
        yield
    finally:
        use_frequency(old)


def spp_thickness_um(l=1):
    """Thickness of a 2 pi step ramp, lambda0/(n0-1) (the s04 slab), wrapped plates."""
    t = LAM0_UM / (n_index(SPP_MAT).real - 1.0)
    return t if SPP_WRAP else abs(l) * t


# =============================================================================
# MATERIALS -- the model of the clinochlore chat (Meep's own formula):
#   eps(f) = (1 + i sigma_D/(2 pi f)) [eps_inf + sum_m d_eps_m f_m^2/(f_m^2 - f^2 - i f g_m)]
# A loss tangent tan_d at the design frequency f0 enters as sigma_D = 2 pi f0 tan_d.
# =============================================================================
MATERIALS = {
    "vacuum": dict(eps_inf=1.0, ref="vacuum"),
    "hdpe": dict(eps_inf=1.52 ** 2, tan_d=knob("TAN_D_HDPE", 0.0),
                 ref="HDPE, n = 1.52 (your SPP example)"),
    "si_hr": dict(eps_inf=11.68, tan_d=knob("TAN_D_SI", 1e-4),
                  ref="high-resistivity Si, n = 3.418, tan d ~ 1e-4 near 0.3 THz"),
    "clinochlore_a": dict(eps_inf=4.17, lorentz=[(1.129e12, 0.11, 0.059e12)],
                          ref="clinochlore E || a, Lorentz fit of Kawahala et al. 2024"),
    "clinochlore_b": dict(eps_inf=4.17, lorentz=[(1.135e12, 0.11, 0.053e12)],
                          ref="clinochlore E || b, Lorentz fit of Kawahala et al. 2024"),
}


TABLE = {k: dict(v) for k, v in MATERIALS.items()}      # measured values, for comparison


def _load_dft_materials():
    """Wall materials from s03 (outputs/materials/<name>.json) replace the table
    entries when OAM_MAT_SOURCE = dft. With OAM_EPS_INF_FROM = exp the electronic
    eps_inf is set so that Re eps(f0) equals the measured (table) value:
    eps_inf = eps_table - Re sum_m d_eps_m f_m^2/(f_m^2 - f0^2 - i f0 g)."""
    if MAT_SOURCE != "dft":
        return
    f0 = FREQ_GHZ * 1e9
    for name in DFT_OF:
        p = os.path.join(D_MAT, f"{name}.json")
        if os.path.exists(p):
            with open(p) as f:
                d = json.load(f)
            lor = [tuple(m[:3]) for m in d["lorentz"]]
            eps_inf, ref = d["eps_inf"], d["ref"]
            tan_d = d.get("tan_d", 0.0)
            sig = d.get("sigma_S_m")
            if sig is None:
                mm = re.search(r"rho = ([0-9.eE+-]+) Ohm cm", ref)
                sig = 1.0 / (float(mm.group(1)) * 1e-2) if mm else None
            if sig:      # tan d = sigma / (2 pi f0 eps0 eps'(f0)) at THIS design frequency
                e_r = eps_inf + sum((de * fm ** 2 / (fm ** 2 - f0 ** 2 - 1j * f0 * g)).real
                                    for fm, de, g in lor)
                tan_d = sig / (2 * math.pi * f0 * EPS0_SI * e_r)
            if EPS_INF_FROM == "exp":
                ph = sum((de * fm ** 2 / (fm ** 2 - f0 ** 2 - 1j * f0 * g)).real for fm, de, g in lor)
                eps_inf = TABLE[name]["eps_inf"] - ph
                ref += f"; eps_inf set to the measured n (OAM_EPS_INF_FROM=exp; DFT {d['eps_inf']:.4f})"
            MATERIALS[name] = dict(eps_inf=eps_inf, tan_d=tan_d, lorentz=lor, sigma_S_m=sig,
                                   ref=ref, dft=True, eps_inf_dft=d["eps_inf"])


def require_dft(*names):
    """Stop with a clear message if a DFT material is needed but missing."""
    if MAT_SOURCE != "dft":
        return
    miss = [n for n in names if not MATERIALS.get(n, {}).get("dft")]
    if miss:
        raise SystemExit(f"DFT material(s) {miss} missing in {D_MAT}: run s01-s03 first "
                         "(or export OAM_MAT_SOURCE=table to use tabulated values)")


def meep_dt_s(res_px_per_um, courant=0.5):
    """Meep time step in seconds for a resolution in px/um."""
    return courant / res_px_per_um / C_UM_S


def off_grid(z, z_edge, res, frac=0.25):
    """Move a DFT monitor position z to frac of a pixel past the grid point below it
    (grid points at z_edge + i/res). Positions built from lambda/4 multiples can land
    exactly on a grid point, where Meep's point DFT can return 0 (seen in 1D)."""
    return z_edge + (math.floor((z - z_edge) * res + 1e-6) + frac) / res


def hz_to_meep(f_hz):
    return f_hz / C_UM_S


def eps_model(name, f_meep):
    m = MATERIALS[name]
    f = np.asarray(f_meep, dtype=float)
    eps = np.full(f.shape, m["eps_inf"], dtype=complex)
    for (fm_hz, deps, g_hz) in m.get("lorentz", []):
        fm, g = hz_to_meep(fm_hz), hz_to_meep(g_hz)
        eps = eps + deps * fm ** 2 / (fm ** 2 - f ** 2 - 1j * f * g)
    if m.get("tan_d", 0.0):
        eps = (1 + 1j * 2 * np.pi * F0_MEEP * m["tan_d"] / (2 * np.pi * f)) * eps
    return eps


def split_modes(name, dt_s=None, with_loss=False):
    """Lorentz modes that a Meep run with time step dt_s can resolve (2 pi f dt < K_STAB),
    and eps_inf with the faster modes folded in, as in the clinochlore chain (modes above
    20 THz went into eps_inf for a stable time step). A folded mode adds its value at f0,
    Re[d_eps f_m^2/(f_m^2 - f0^2 - i f0 g)] (exact at f0, d_eps (f0/f_m)^2 off at f = 0),
    and its absorption Im[...] at f0 is returned (with_loss) so meep_medium keeps it."""
    m = MATERIALS[name]
    keep, eps, im_fold = [], m["eps_inf"], 0.0
    f0 = FREQ_GHZ * 1e9
    for (fm, de, g) in m.get("lorentz", []):
        if dt_s is not None and 2 * np.pi * fm * dt_s >= K_STAB:
            term = de * fm ** 2 / (fm ** 2 - f0 ** 2 - 1j * f0 * g)
            eps += term.real
            im_fold += term.imag
        else:
            keep.append((fm, de, g))
    return (eps, keep, im_fold) if with_loss else (eps, keep)


def meep_medium(name, dt_s=None):
    """Meep medium of a wall: eps_inf (+ folded modes), one LorentzianSusceptibility per
    resolvable DFT mode, and D_conductivity sigma_D = 2 pi f0 tan_eff with
    tan_eff = tan_d (free carriers) + Im(folded modes at f0) / Re eps(f0)."""
    import meep as mp
    m = MATERIALS[name]
    eps, keep, im_fold = split_modes(name, dt_s, with_loss=True)
    sus = [mp.LorentzianSusceptibility(frequency=hz_to_meep(fm), gamma=hz_to_meep(g), sigma=de)
           for (fm, de, g) in keep]
    kw = dict(epsilon=eps, E_susceptibilities=sus)
    tan_eff = m.get("tan_d", 0.0) + im_fold / eps_model(name, np.array([F0_MEEP]))[0].real
    if tan_eff:
        kw["D_conductivity"] = 2 * np.pi * F0_MEEP * tan_eff
    return mp.Medium(**kw)


_load_dft_materials()


def n_index(name, f_meep=None):
    return np.sqrt(eps_model(name, F0_MEEP if f_meep is None else f_meep))


def mirror_layers():
    """[(material, thickness_um), ...] from the outside to the cavity side."""
    dh = MIRROR_ORDER_H * LAM0_UM / (4 * n_index(MIRROR_HIGH).real)
    dl = MIRROR_ORDER_L * LAM0_UM / (4 * n_index(MIRROR_LOW).real)
    lay = []
    for i in range(MIRROR_NH):
        lay.append((MIRROR_HIGH, dh))
        if i < MIRROR_NH - 1:
            lay.append((MIRROR_LOW, dl))
    return lay


# =============================================================================
# CAVITY AND LENS FORMULAS (used by s07; everything else reads design.json)
# =============================================================================
def gouy_from_g(g):
    """One-way Gouy phase of a symmetric two-mirror cavity: phi = arccos(+-sqrt(g1 g2))
    (paper Eq. 1/8); '-' branch for the lower-left quadrant (g < 0)."""
    return math.acos(-abs(g)) if GOUY_QUADRANT == "lower" else math.acos(abs(g))


def airy_T(rho, delta):
    """Transmitted fraction of a mode detuned by round-trip phase delta from resonance,
    relative to the peak: (1-rho)^2 / |1 - rho e^{i delta}|^2, rho = |r1 r2|."""
    return (1 - rho) ** 2 / np.abs(1 - rho * np.exp(1j * delta)) ** 2


def gouy_range():
    """Allowed one-way Gouy phases. Symmetric cavity: w_m/w0c = sqrt(2/(1+g)) <= K_WM
    gives |g| <= 1 - 2/K_WM^2; |g| >= G_MIN keeps away from the confocal point."""
    gmax = 1 - 2 / K_WM ** 2
    if GOUY_QUADRANT == "lower":          # g < 0, R < D < 2R (as in the paper)
        return math.acos(-G_MIN), math.acos(-gmax)
    return math.acos(gmax), math.acos(G_MIN)


def leak_vs_gouy(rho, pw, n_t, phi):
    """Fraction of the input power in orders N != n_t that the cavity transmits when it is
    resonant for order n_t, for each phi. pw[(p, l)] = input power in LG_{p,l} (cavity
    basis); LG_{p,l} is detuned by 2 (2p + |l| - n_t) phi per round trip. Modes with
    N = n_t (e.g. LG_{1,0} and LG_{0,2} for n_t = 2) are resonant too and not counted."""
    num = np.zeros_like(phi)
    den = 0.0
    for (p, l), P in pw.items():
        N = 2 * p + abs(l)
        if N == n_t:
            continue
        num += P * airy_T(rho, 2 * (N - n_t) * phi)
        den += P
    return num / max(den, 1e-300)


def cavity_from_gouy(phi, w0c_mm):
    """Symmetric cavity with one-way Gouy phase phi and waist w0c:
         g = cos(phi),  z_Rc = pi w0c^2 / lambda,
         D = 2 z_Rc sqrt((1-g)/(1+g)),  R = D / (1-g)."""
    g = math.cos(phi)
    zrc = math.pi * w0c_mm ** 2 / LAM_MM
    D = 2 * zrc * math.sqrt((1 - g) / (1 + g))
    R = D / (1 - g)
    return dict(g=g, zrc=zrc, D=D, R=R)


def cavity_geometry(phi, w0c_mm, n_ref, arg_r_sum):
    """Symmetric cavity for one-way Gouy phase phi and waist w0c, with the length put on the
    Eq. 1 resonance of order n_ref; returns phi, g, R, D, q, z_Rc, w0c, w_m, a (mm)."""
    cv = cavity_from_gouy(phi, w0c_mm)
    R = cv["R"]
    D, q = resonant_length(R, cv["D"], n_ref, arg_r_sum)
    g = 1 - D / R
    zrc = math.sqrt(D * (2 * R - D)) / 2
    w0 = math.sqrt(LAM_MM * zrc / math.pi)
    w_m = w0 * math.sqrt(1 + (D / (2 * zrc)) ** 2)
    return dict(phi=gouy_from_g(g), g=g, R=R, D=D, q=q, zrc=zrc, w0c=w0, w_m=w_m,
                a=aperture_radius(w_m, AP_LOSS))


def roundtrip_gouy(R, D, a, w_m, modes=None, grid=None):
    """One Fox-Li round trip of each LG_{p,l}(w_m, -R), starting at M1 and heading to M2
    (exact angular spectrum, spherical mirror sag, aperture a, r = 1):
       gamma = <start | after one round trip>,  Gouy_sim = -arg(gamma e^{-2ikD})  (mod 2 pi)
    and its difference from the paraxial 2 (N+1) phi (the non-paraxial / spherical-mirror
    correction, which grows ~ N^2 and decides which high orders leak).
    left = 1 - |gamma|^2: power that left the starting mode in one round trip (aperture
    clipping + conversion into other LG modes by the spherical mirrors / exact propagation).
    Returns {(p, l): dict(gouy_sim, gouy_formula, diff, left)} in rad."""
    if grid is None:
        dx = DX_LAM * LAM_MM
        grid = Grid(fast_n(K_WIN * 2 * a / dx), dx)
    G = grid
    AP = (G.R <= a).astype(float)
    PH = mirror_phase(G, R, inside=True)
    phi = gouy_from_g(1 - D / R)
    wrap = lambda v: (v + math.pi) % (2 * math.pi) - math.pi
    out = {}
    for p, l in (modes or MODES):
        N = 2 * p + abs(l)
        a0 = lg_mode(p, l, w_m, -R, G.X, G.Y)
        b = PH * AP * G.prop(a0, D, absorb=False)
        a1 = PH * AP * G.prop(b, D, absorb=False)
        gam = np.vdot(a0, a1) / np.vdot(a0, a0)
        meas = (-np.angle(gam * np.exp(-2j * K0_MM * D))) % (2 * math.pi)
        form = (2 * (N + 1) * phi) % (2 * math.pi)
        out[(p, l)] = dict(gouy_sim=float(meas), gouy_formula=float(form),
                           diff=float(wrap(meas - form)), left=float(1 - abs(gam) ** 2))
    return out


def leak_exact(rho, pw, n_t, phi, diff, d_ref):
    """leak_vs_gouy with the simulated round-trip phases: mode m is detuned from the
    setting (resonant at the round-trip correction d_ref) by 2 (N_m - N_t) phi + diff_m - d_ref."""
    num = np.zeros_like(np.asarray(phi, float))
    den = 0.0
    for (p, l), P in pw.items():
        N = 2 * p + abs(l)
        if N == n_t:
            continue
        num = num + P * airy_T(rho, 2 * (N - n_t) * np.asarray(phi) + diff.get((p, l), 0.0)
                               - d_ref)
        den += P
    return num / max(den, 1e-300)


def resonant_length(R_mm, D_guess, N, arg_r_sum):
    """Paper Eq. 1 with the mirror phases: 2 k D - 2 (N+1) phi(D) + arg(r1 r2) = 2 pi q.
    Solved (Newton) for the D nearest to D_guess."""
    def theta(D):
        return 2 * K0_MM * D - 2 * (N + 1) * gouy_from_g(1 - D / R_mm) + arg_r_sum
    q = round(theta(D_guess) / (2 * np.pi))
    D = D_guess
    for _ in range(50):
        h = 1e-6
        f = theta(D) - 2 * np.pi * q
        D -= f / ((theta(D + h) - theta(D - h)) / (2 * h))
        if abs(f) < 1e-13:
            break
    return D, q


def delta_l(l, l_t, phi):
    """Paper Eq. 2: length change that moves the resonance from |l_t| to |l| (p = 0),
    folded into one free spectral range (-lambda/4, lambda/4]."""
    d = (LAM_MM / 2) * (abs(l) - abs(l_t)) * phi / np.pi
    return (d + LAM_MM / 4) % (LAM_MM / 2) - LAM_MM / 4


def lg_tail(p, l, t):
    """Power of LG_{p,l} outside t = 2 r^2/w^2:
       P_out(t) = p!/(p+|l|)! int_t^inf s^|l| [L_p^|l|(s)]^2 e^-s ds."""
    from scipy.integrate import quad
    from scipy.special import eval_genlaguerre, gammaln
    al = abs(l)
    c = math.exp(gammaln(p + 1) - gammaln(p + al + 1))
    f = lambda s: s ** al * eval_genlaguerre(p, al, s) ** 2 * math.exp(-s)
    hi = max(t, 0.0) + 60.0 + 8 * (2 * p + al)
    return c * quad(f, max(t, 0.0), hi, limit=400, epsabs=1e-16, epsrel=1e-10)[0]


def lg_radius(p, l, w, loss):
    """Radius a outside which LG_{p,l} (spot w) has the fraction `loss` of its power."""
    from scipy.optimize import brentq
    N = 2 * p + abs(l)
    t = brentq(lambda t: lg_tail(p, l, t) - loss, 1e-9, 4 * N + 200)
    return w * math.sqrt(t / 2)


def modes_radius(w, loss, modes=None):
    """Largest lg_radius over the input modes (the widest mode sets the size)."""
    return max(lg_radius(p, l, w, loss) for p, l in (modes or MODES))


def aperture_radius(w_m, loss):
    """Mirror radius a: the widest input mode loses `loss` of its power outside a."""
    return modes_radius(w_m, loss)


def lens_for_cavity(q_in_lens, zrc):
    """Single thin lens that turns the beam q_in (at the lens) into the cavity mode
    (waist zrc at distance d2 behind the lens):
         d2 = sqrt(zrc (pi w_L^2/lambda - zrc)),  1/f = 1/R_L + d2/(d2^2 + zrc^2)."""
    w_L, R_L = q_to_wR(q_in_lens)
    a = math.pi * w_L ** 2 / LAM_MM
    if a <= zrc:
        return None
    d2 = math.sqrt(zrc * (a - zrc))
    inv_f = (0.0 if not np.isfinite(R_L) else 1.0 / R_L) + d2 / (d2 ** 2 + zrc ** 2)
    return dict(d2=d2, f=1.0 / inv_f, w_L=w_L, R_L=R_L)


def fast_n(n):
    from scipy.fft import next_fast_len
    return int(next_fast_len(int(math.ceil(n))))


def design():
    """The s07 design (cavity, lens, layout, grid, counts) as a dict."""
    with open(DESIGN_JSON) as f:
        return json.load(f)


def mirror():
    with open(MIRROR_JSON) as f:
        d = json.load(f)
    for k in ("r_out", "r_in", "t", "t_rev"):
        d[k] = complex(*d[k])
    return d


# =============================================================================
# SOURCE POWER
# =============================================================================
def power_W(fields, dx_mm):
    """<P> = (1/2) eps0 c sum |E|^2 dA  (E phasor in V/m, dx in mm)."""
    s = sum(np.sum(np.abs(F) ** 2) for F in fields if F is not None)
    return 0.5 * EPS0_SI * C_SI * s * (dx_mm * 1e-3) ** 2


# =============================================================================
# FOURIER GRID AND ANGULAR-SPECTRUM PROPAGATION ("the Fourier trick")
# =============================================================================
try:
    import scipy.fft as _sfft
except Exception:          # pragma: no cover
    _sfft = None


def fft2(a):
    if _sfft is not None:
        return _sfft.fft2(a, axes=(-2, -1), workers=N_THREADS)
    return np.fft.fft2(a, axes=(-2, -1))


def ifft2(a):
    if _sfft is not None:
        return _sfft.ifft2(a, axes=(-2, -1), workers=N_THREADS)
    return np.fft.ifft2(a, axes=(-2, -1))


class Grid:
    """Square grid x = (i - n/2) dx (mm), arrays indexed [ix, iy]."""

    def __init__(self, n, dx_mm):
        self.n = int(n)
        self.dx = float(dx_mm)
        self.x = (np.arange(self.n) - self.n // 2) * self.dx
        self.X, self.Y = np.meshgrid(self.x, self.x, indexing="ij")
        self.R = np.hypot(self.X, self.Y)
        self.k = 2 * np.pi * np.fft.fftfreq(self.n, d=self.dx)
        KX, KY = np.meshgrid(self.k, self.k, indexing="ij")
        kt2 = KX ** 2 + KY ** 2
        self.prop_mask = kt2 < K0_MM ** 2
        self.KZ = np.sqrt(np.where(self.prop_mask, K0_MM ** 2 - kt2, 0.0))
        self._H = {}
        e = self.n * self.dx / 2               # soft absorber in the outer 12 %
        g = 0.12 * e
        rr = np.maximum(np.abs(self.X), np.abs(self.Y))
        self.edge = np.where(rr < e - g, 1.0,
                             np.cos(0.5 * np.pi * np.clip((rr - (e - g)) / g, 0, 1)) ** 2)

    def H(self, d_mm):
        key = round(float(d_mm), 9)
        h = self._H.get(key)
        if h is None:
            # E(t) = Re[E e^{-iwt}]  ->  forward propagator e^{+i kz d}, evanescent removed
            h = np.where(self.prop_mask, np.exp(1j * self.KZ * d_mm), 0.0)
            if len(self._H) > 10:
                self._H.pop(next(iter(self._H)))
            self._H[key] = h
        return h

    def prop(self, E, d_mm, absorb=True):
        """Exact (non-paraxial) angular-spectrum propagation over d_mm."""
        out = ifft2(fft2(E) * self.H(d_mm))
        return out * self.edge if absorb else out

    def from_meep(self, E, xs_um, ys_um):
        """Meep near field -> this grid, by a direct (matrix) Fourier transform onto
        this grid's k samples, removal of |k| > k0, inverse FFT. No interpolation;
        exact for every propagating plane-wave component."""
        xs = np.asarray(xs_um) * 1e-3
        ys = np.asarray(ys_um) * 1e-3
        Ax = np.exp(-1j * np.outer(self.k, xs))
        Ay = np.exp(-1j * np.outer(self.k, ys))
        F = (Ax @ np.asarray(E, complex) @ Ay.T) * (xs[1] - xs[0]) * (ys[1] - ys[0])
        F = np.where(self.prop_mask, F, 0.0)
        ph = np.exp(-1j * self.k * (self.n // 2) * self.dx)
        return ifft2(F * ph[:, None] * ph[None, :]) / self.dx ** 2


def lens_phase(grid, f_mm, model=None):
    """Thin lens L1. paraxial (default): t = exp(-i k r^2 / 2f), the lens of the ABCD design;
    it images the whole LG_{p,l} basis of the input onto the cavity basis (keeps p and l).
    ideal: t = exp(-i k (sqrt(r^2 + f^2) - f)), perfect only for a collimated input; for the
    diverging 36-mode beam it adds spherical aberration that mixes p within each l."""
    model = (model or LENS_MODEL).lower()
    if model == "ideal":
        return np.exp(-1j * K0_MM * (np.sqrt(grid.R ** 2 + f_mm ** 2) - f_mm))
    return np.exp(-1j * K0_MM * grid.R ** 2 / (2 * f_mm))


def mirror_phase(grid, R_mm, inside=True):
    """Reflection phase from the mirror sag s = R - sqrt(R^2 - r^2):
    concave from the cavity side exp(-2iks) (focusing), convex from outside exp(+2iks)."""
    rr = np.minimum(grid.R, 0.999 * R_mm)
    sag = R_mm - np.sqrt(R_mm ** 2 - rr ** 2)
    return np.exp((-2j if inside else 2j) * K0_MM * sag)


# =============================================================================
# OAM (l) SPECTRUM: E(r, th) = sum_l c_l(r) e^{i l th},  P_l = 2 pi int |c_l|^2 r dr
# (both polarizations added; l about +z = the propagation direction)
# =============================================================================
def polar_sample(E, x0, dx, r, nth, order=3):
    from scipy.ndimage import map_coordinates
    th = 2 * np.pi * np.arange(nth) / nth
    RR, TT = np.meshgrid(r, th, indexing="ij")
    co = np.array([(RR * np.cos(TT) - x0) / dx, (RR * np.sin(TT) - x0) / dx])
    re = map_coordinates(np.real(E), co, order=order, mode="constant")
    im = map_coordinates(np.imag(E), co, order=order, mode="constant")
    return re + 1j * im


def azimuthal_coeffs(E, x0, dx, r, nth):
    """c_l(r) for l = fftfreq(nth)*nth, array [ir, il]."""
    return np.fft.fft(polar_sample(E, x0, dx, r, nth), axis=1) / nth


def oam_spectrum(fields, x, r_max=None, nr=None, lmin=None, lmax=None):
    """OAM power spectrum of complex fields (V/m) on a square grid x (mm)."""
    lmin = L_REC_MIN if lmin is None else lmin
    lmax = L_REC_MAX if lmax is None else lmax
    x = np.asarray(x)
    dx = float(x[1] - x[0])
    if r_max is None:
        r_max = 0.98 * min(abs(x[0]), abs(x[-1]))
    nr = nr or max(200, int(2 * r_max / dx))
    dr = r_max / nr
    r = (np.arange(nr) + 0.5) * dr
    P = np.zeros(NTH)
    for F in fields:
        if F is None:
            continue
        c = azimuthal_coeffs(F, x[0], dx, r, NTH)
        P += 2 * np.pi * np.sum(np.abs(c) ** 2 * r[:, None] * dr, axis=0)
    P *= 0.5 * EPS0_SI * C_SI * 1e-6
    lall = np.rint(np.fft.fftfreq(NTH) * NTH).astype(int)
    tot = P.sum()
    ls = np.arange(lmin, lmax + 1)
    Pl = np.array([P[lall == l].sum() for l in ls])
    frac = Pl / tot if tot > 0 else Pl * 0
    XX, YY = np.meshgrid(x, x, indexing="ij")
    inside = XX ** 2 + YY ** 2 <= r_max ** 2
    tot_grid = power_W([np.where(inside, F, 0) for F in fields if F is not None], dx)
    dom = int(ls[np.argmax(Pl)])
    return dict(l=ls, P=Pl, frac=frac, total=float(tot), total_grid=float(tot_grid),
                mean_l=float(np.sum(lall * P) / tot) if tot > 0 else 0.0,
                dominant=dom, purity=float(frac[ls == dom][0]), r_max=r_max)


# =============================================================================
# LAGUERRE-GAUSS MODES (int |u|^2 dA = 1)
#   u_pl = C (sqrt2 r/w)^|l| L_p^|l|(2r^2/w^2) e^{-r^2/w^2} e^{+ikr^2/2Rc} e^{il th}
#   Rc > 0 diverging, Rc < 0 converging, 1/q = 1/Rc - i lambda/(pi w^2)
# =============================================================================
def q_to_wR(q):
    iq = 1.0 / q
    w = math.sqrt(-LAM_MM / (math.pi * iq.imag))
    Rc = math.inf if abs(iq.real) < 1e-15 else 1.0 / iq.real
    return w, Rc


def wR_to_q(w, Rc):
    return 1.0 / ((0.0 if not np.isfinite(Rc) else 1.0 / Rc) - 1j * LAM_MM / (math.pi * w ** 2))


def lg_mode(p, l, w, Rc, X, Y, k=None):
    """LG_{p,l} with spot w and wavefront radius Rc at the working frequency (or wavenumber k)."""
    from scipy.special import eval_genlaguerre, gammaln
    k = K0_MM if k is None else k
    al = abs(l)
    r2 = X ** 2 + Y ** 2
    Cn = math.sqrt(2.0 / math.pi) * math.exp(0.5 * (gammaln(p + 1) - gammaln(p + al + 1))) / w
    u = Cn * (np.sqrt(2.0 * r2) / w) ** al * eval_genlaguerre(p, al, 2 * r2 / w ** 2) \
        * np.exp(-r2 / w ** 2) * np.exp(1j * l * np.arctan2(Y, X))
    if np.isfinite(Rc):
        u = u * np.exp(1j * k * r2 / (2 * Rc))
    return u


# =============================================================================
# I/O
# =============================================================================
def cjson(z):
    return [float(np.real(z)), float(np.imag(z))]


def jsave(path, obj):
    def conv(o):
        if isinstance(o, complex):
            return cjson(o)
        if hasattr(o, "tolist"):
            return o.tolist()
        return str(o)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=conv)


def save_monitor(name, Ex, Ey, x_mm, crop=True, **meta):
    """Monitor file outputs/fields/mon_<name>.npz: complex Ex, Ey (V/m) on the square grid
    x (mm), cropped to the region that holds all but 1e-9 of the power. meta: stage, step,
    where, and the LG basis (w_mm, Rc_mm) of the beam at this plane, used for the (p, l)
    decomposition and to remove the wavefront curvature in the phase maps."""
    Ey = np.zeros_like(Ex) if Ey is None else Ey
    x_mm = np.asarray(x_mm, float)
    if crop:
        sl = crop_box(Ex, Ey, x_mm)
        Ex, Ey, x_mm = Ex[sl, sl], Ey[sl, sl], x_mm[sl]
    np.savez_compressed(os.path.join(D_FIELDS, f"mon_{name}.npz"),
                        Ex=np.asarray(Ex, np.complex64), Ey=np.asarray(Ey, np.complex64),
                        x=x_mm, meta=json.dumps(meta))


def load_monitor(name):
    d = np.load(os.path.join(D_FIELDS, f"mon_{name}.npz"))
    return (d["Ex"].astype(complex), d["Ey"].astype(complex), d["x"],
            json.loads(str(d["meta"])))


def fmt_W(p):
    """Power with an SI prefix."""
    for f, u in ((1e9, "GW"), (1e6, "MW"), (1e3, "kW"), (1.0, "W"), (1e-3, "mW")):
        if abs(p) >= f:
            return f"{p/f:.4g} {u}"
    return f"{p:.3g} W"


def banner(title):
    print("=" * 78, flush=True)
    print(title, flush=True)
    print("=" * 78, flush=True)


def print_inputs():
    print(f"   input: flat spectrum {F_MIN_GHZ:g}-{F_MAX_GHZ:g} GHz, {fmt_W(P_IN_W)} in total "
          f"({S_IN_W_GHZ*1e3:.4g} mW/GHz); design frequency f0 = {FREQ_GHZ:g} GHz "
          f"(lambda0 = {LAM0_MM:.4f} mm)")
    print(f"   arms l = {L_ARMS} (SPP of charge l, {N_STEPS} facets per 2 pi, "
          f"{'wrapped' if SPP_WRAP else 'full ramp'}), ARM_FIT={ARM_FIT}, W0_RULE={W0_RULE}, "
          f"COMBINER={COMBINER}; cavity settings N = {N_SET} (SET_RULE={SET_RULE})")
    print(f"   arm waists (mm): " + ", ".join(f"l={l}: {arm_waist_mm(l, FREQ_GHZ):.3f}" for l in L_ARMS)
          + f";  plate-plane basis w_b = {W_B0_MM:.3f} mm, z_Rb = {ZR_B_MM:.2f} mm")


def lg_radial(p, l, w, Rc, r, k=None):
    """Radial part of lg_mode (theta = 0): u_pl(r, th) = lg_radial(r) e^{i l th}."""
    r = np.asarray(r, float)
    return lg_mode(p, l, w, Rc, r, np.zeros_like(r), k=k)


def lg_decompose(E, x, w, Rc, pmax=None, lmin=None, lmax=None, r_max=None, nr=None):
    """Power of field E (V/m, square grid x in mm) in each LG_{p,l}(w, Rc).
    E(r, th) = sum_l c_l(r) e^{il th} (azimuthal FFT), then
    a_pl = int conj(R_pl(r)) c_l(r) 2 pi r dr and P_pl = (1/2) eps0 c |a_pl|^2.
    Returns dict(p, l, A [p, l] complex (sqrt W), P [p, l] W, total W, captured)."""
    pmax = P_REC[-1] if pmax is None else pmax
    lmin = L_REC_MIN if lmin is None else lmin
    lmax = L_REC_MAX if lmax is None else lmax
    x = np.asarray(x)
    dx = float(x[1] - x[0])
    if r_max is None:
        r_max = 0.98 * min(abs(x[0]), abs(x[-1]))
    nr = nr or max(300, int(3 * r_max / dx))
    dr = r_max / nr
    r = (np.arange(nr) + 0.5) * dr
    c = azimuthal_coeffs(E, x[0], dx, r, NTH)                     # [r, l_all]
    lall = np.rint(np.fft.fftfreq(NTH) * NTH).astype(int)
    ls = np.arange(lmin, lmax + 1)
    ps = np.arange(pmax + 1)
    kap = math.sqrt(0.5 * EPS0_SI * C_SI * 1e-6)
    A = np.zeros((len(ps), len(ls)), complex)
    for j, l in enumerate(ls):
        cl = c[:, np.where(lall == l)[0][0]]
        for i, p in enumerate(ps):
            A[i, j] = kap * np.sum(np.conj(lg_radial(p, l, w, Rc, r)) * cl * 2 * np.pi * r * dr)
    tot = 0.5 * EPS0_SI * C_SI * 1e-6 * 2 * np.pi * np.sum(np.abs(c) ** 2 * r[:, None] * dr)
    P = np.abs(A) ** 2
    return dict(p=ps, l=ls, A=A, P=P, total=float(tot), captured=float(P.sum() / max(tot, 1e-300)))


def crop_box(Ex, Ey, x, keep=1 - 1e-9, margin=1.25):
    """Smallest centred square that holds `keep` of the power, times `margin`."""
    I = np.abs(Ex) ** 2 + (0 if Ey is None else np.abs(Ey) ** 2)
    rr = np.maximum(np.abs(x)[:, None], np.abs(x)[None, :]).ravel()
    o = np.argsort(rr)
    cs = np.cumsum(I.ravel()[o])
    if cs[-1] <= 0:
        return slice(None)
    h = margin * rr[o][min(np.searchsorted(cs, keep * cs[-1]), len(o) - 1)]
    ii = np.where(np.abs(x) <= h + 1e-12)[0]
    return slice(ii[0], ii[-1] + 1)


def in_plane_field(Ex, Ey):
    """In-plane field (Ex, Ey) as one complex map: its projection on the main polarization.
    J = [[sum|Ex|^2, sum Ex Ey*], [sum Ey Ex*, sum|Ey|^2]]; e = eigenvector of the largest
    eigenvalue (phase fixed so the larger component of e is real > 0); E_par = e^H (Ex, Ey).
    Returns E_par, e, pol = fraction of the in-plane power in that polarization."""
    J = np.array([[np.vdot(Ex, Ex), np.vdot(Ey, Ex)], [np.vdot(Ex, Ey), np.vdot(Ey, Ey)]])
    w, v = np.linalg.eigh(J)
    e = v[:, -1]
    k = int(np.argmax(np.abs(e)))
    e = e * np.exp(-1j * np.angle(e[k]))
    return np.conj(e[0]) * Ex + np.conj(e[1]) * Ey, e, float(w[-1].real / max(w.sum().real, 1e-300))


def clean_figs(prefix):
    """Remove the figures an earlier run of this step left (so no stale plots remain)."""
    import glob
    for f in glob.glob(os.path.join(D_FIGS, prefix + "*.png")) + glob.glob(os.path.join(D_FIGS, prefix + "*.svg")):
        os.remove(f)


def phase_winding(E, x, r, nth=None):
    """Phase circulation W(r) = (1/2 pi) closed-integral d(arg E) around circles of radius r:
    the net vortex charge inside r (= l for a pure LG_{p,l}). Phase steps are wrapped to
    (-pi, pi], so nth must resolve the phase (8 points per 2 pi of the highest l)."""
    nth = nth or NTH
    S = polar_sample(E, x[0], float(x[1] - x[0]), np.asarray(r), nth)        # [r, th]
    d = np.angle(np.roll(S, -1, axis=1) / np.where(S == 0, 1e-300, S))
    return d.sum(axis=1) / (2 * np.pi)


def radial_nodes(c, r, eps=0.03):
    """Number of radial nodes of one azimuthal component c_l(r) (curvature removed):
    rotate by the phase that makes it most real, then count sign changes between lobes
    whose peak exceeds eps x the largest lobe. A pure LG_{p,l} has exactly p nodes.
    Returns (nodes, node radii, imaginary residue |Im|/|c| -- large if p is mixed)."""
    w = r * np.abs(c) ** 2
    a = 0.5 * np.angle(np.sum(w * np.exp(2j * np.angle(c))))
    u = np.real(c * np.exp(-1j * a))
    resid = float(np.sqrt(np.sum(r * np.imag(c * np.exp(-1j * a)) ** 2) / max(np.sum(r * np.abs(c) ** 2), 1e-300)))
    sgn = np.sign(u)
    lobes, cur, peak, start = [], sgn[0], 0.0, 0
    for i in range(len(u)):
        if sgn[i] != cur and sgn[i] != 0:
            lobes.append((cur, peak, start, i)); cur, peak, start = sgn[i], 0.0, i
        peak = max(peak, abs(u[i]))
    lobes.append((cur, peak, start, len(u)))
    big = max(lb[1] for lb in lobes)
    keep = [lb for lb in lobes if lb[1] >= eps * big]
    merged = []
    for lb in keep:
        if merged and merged[-1][0] == lb[0]:
            merged[-1] = (lb[0], max(merged[-1][1], lb[1]), merged[-1][2], lb[3])
        else:
            merged.append(lb)
    radii = [float(r[lb[2]]) for lb in merged[1:]]
    return len(merged) - 1, radii, resid


# =============================================================================
# THIN FILMS (transfer matrix), SPIRAL PHASE PLATES
# =============================================================================
def tmm(stack, f_meep, sin_th=0.0):
    """Exact transfer matrix of a stack [(material, d_um), ...] in vacuum at Meep frequencies
    f (normal or TE oblique incidence, e^{-iwt}). Returns r (front surface) and t (front ->
    back surface; a vacuum layer of thickness d gives t = e^{ikd})."""
    f = np.atleast_1d(np.asarray(f_meep, float))
    k = 2 * np.pi * f
    M = np.zeros((len(f), 2, 2), complex)
    M[:, 0, 0] = M[:, 1, 1] = 1.0
    for mat, d in stack:
        n = np.sqrt(eps_model(mat, f))
        eta = np.sqrt(n ** 2 - sin_th ** 2)
        de = k * eta * d
        L = np.empty_like(M)
        L[:, 0, 0] = np.cos(de)
        L[:, 0, 1] = -1j * np.sin(de) / eta
        L[:, 1, 0] = -1j * eta * np.sin(de)
        L[:, 1, 1] = np.cos(de)
        M = M @ L
    e0 = es = np.sqrt(1 - sin_th ** 2 + 0j)
    t = 2 * e0 / (e0 * M[:, 0, 0] + e0 * es * M[:, 0, 1] + M[:, 1, 0] + es * M[:, 1, 1])
    r = t * (M[:, 0, 0] + M[:, 0, 1] * es) - 1
    return r, t


def spp_step_um():
    """Facet height h = lambda0 / ((n0 - 1) N_STEPS): N_STEPS facets make 2 pi at f0."""
    return LAM0_UM / ((n_index(SPP_MAT).real - 1.0) * N_STEPS)


def spp_facets(l):
    """Thickness (um) of the K facets of the plate of charge l, facet j spanning the azimuth
    [2 pi j/K, 2 pi (j+1)/K). Wrapped: K = |l| N_STEPS, thickness base + ((j mod N_STEPS)+1) h
    (the phase rises with the azimuth for l > 0, falls for l < 0); full ramp: (j+1) h."""
    if l == 0:
        return np.zeros(0)
    K = abs(l) * N_STEPS
    j = np.arange(K)
    lev = (j % N_STEPS) + 1 if SPP_WRAP else j + 1
    if l < 0:
        lev = lev[::-1]
    return SPP_BASE_UM + lev * spp_step_um()


def facet_tau(h_um, f_ghz):
    """Thin-element transmission of a facet of thickness h relative to the same thickness of
    vacuum, tau = t_slab(h, f) e^{-i k h}: the phase k (n - 1) h, the Fresnel/etalon amplitude
    and the absorption of the DFT material. Returns [f, facet]."""
    fm = np.asarray(f_ghz, float) * 1e9 / C_UM_S
    hs = np.asarray(h_um, float)
    uniq, inv = np.unique(np.round(hs, 9), return_inverse=True)
    out = np.empty((len(fm), len(uniq)), complex)
    for i, h in enumerate(uniq):
        _, t = tmm([(SPP_MAT, h)], fm)
        out[:, i] = t * np.exp(-2j * np.pi * fm * h)
    return out[:, inv]


def plate_coeffs(l, f_ghz, ms):
    """Azimuthal content of the plate of charge l: tau(theta) = sum_m b_m e^{i m theta},
    b_m = (1/2 pi) int tau e^{-i m theta} = sinc(m/K) e^{-i pi m/K} (1/K) sum_j tau_j e^{-2 pi i m j/K}
    for K facets (exact for the staircase). l = 0: no plate, b_0 = 1. Returns [f, m]."""
    f = np.atleast_1d(np.asarray(f_ghz, float))
    ms = np.asarray(ms, int)
    if l == 0:
        b = np.zeros((len(f), len(ms)), complex)
        b[:, ms == 0] = 1.0
        return b
    h = spp_facets(l)
    K = len(h)
    tau = facet_tau(h, f)                                         # [f, K]
    j = np.arange(K)
    E = np.exp(-2j * np.pi * np.outer(j, ms) / K)                 # [K, m]
    return (tau @ E) / K * (np.sinc(ms / K) * np.exp(-1j * np.pi * ms / K))[None, :]


def plate_map(l, f_ghz, X, Y):
    """2D thin-element transmission of the plate of charge l on a grid (for s09)."""
    if l == 0:
        return np.ones_like(X, dtype=complex)
    h = spp_facets(l)
    K = len(h)
    th = np.mod(np.arctan2(Y, X), 2 * np.pi)
    j = np.minimum((th / (2 * np.pi) * K).astype(int), K - 1)
    tau = facet_tau(h, [f_ghz])[0]
    return tau[j]


def arm_phase(l):
    """Relative phase of arm l at the combiner (equal paths: 0; random: fixed seed)."""
    if ARM_PHASE.strip().lower() == "random":
        return float(np.random.default_rng(ARM_SEED + 1000 * L_ARMS.index(l)).uniform(0, 2 * np.pi))
    return 0.0


# =============================================================================
# EXACT PROPAGATION OF ONE AZIMUTHAL ORDER: quasi-discrete Hankel transform
#   (Guizar-Sicairos & Gutierrez-Vega, JOSA A 21, 53 (2004)). For a rotationally symmetric
#   system (free space, spherical mirrors, round apertures) E(r) e^{i m th} keeps its m, and
#   free space is exactly (non-paraxial) E(kr) -> E(kr) e^{i kz d}, kz = sqrt(k^2 - kr^2).
# =============================================================================
class Hankel:
    """r_k = j_k r_max / S, kr_k = j_k / r_max (j_k: zeros of J_m, S = j_{n+1}).
    Vectors are kept SCALED, s = f(r_k) / |J_{m+1}(j_k)|: then T (real, symmetric, T T = 1)
    is the transform both ways, and s^H s ~ int |f|^2 r dr (Parseval)."""

    def __init__(self, m, n, r_max):
        from scipy.special import jn_zeros, jv
        self.m = abs(int(m))
        z = jn_zeros(self.m, n + 1)
        self.S = float(z[-1])
        j = z[:-1]
        self.r = j * r_max / self.S
        self.kr = j / r_max
        self.J = np.abs(jv(self.m + 1, j))
        self.T = (2.0 / self.S) * jv(self.m, np.outer(j, j) / self.S) / np.outer(self.J, self.J)
        self.n, self.r_max = n, r_max

    def scale(self, f):
        f = np.asarray(f)
        return f / (self.J[:, None] if f.ndim == 2 else self.J)

    def unscale(self, s):
        s = np.asarray(s)
        return s * (self.J[:, None] if s.ndim == 2 else self.J)

    def H(self, k, d):
        kz2 = k ** 2 - self.kr ** 2
        return np.where(kz2 > 0, np.exp(1j * np.sqrt(np.maximum(kz2, 0.0)) * d), 0.0)

    def prop(self, s, k, d):
        h = self.H(k, d)
        return self.T @ ((h[:, None] if np.ndim(s) == 2 else h) * (self.T @ s))


def hankel_n(r_max, f_max_ghz):
    """Points of the Hankel grid: kr_max = S/r_max >= k(f_max) times OVS_HANKEL."""
    k = 2 * np.pi * f_max_ghz * 1e9 / (C_SI * 1e3)
    return int(math.ceil(OVS_HANKEL * k * r_max / np.pi))


def cavity_mode_w(D, R, f_ghz):
    """Spot of the cavity mode at the mirrors at frequency f (symmetric cavity):
    z_Rc = sqrt(D(2R - D))/2 (geometry only), w_m = sqrt(lambda z_Rc/pi) sqrt(1 + (D/2 z_Rc)^2)."""
    lam = C_SI * 1e3 / (f_ghz * 1e9)
    zrc = math.sqrt(D * (2 * R - D)) / 2
    return math.sqrt(lam * zrc / math.pi) * math.sqrt(1 + (D / (2 * zrc)) ** 2), zrc


def roundtrip_hankel(R, D, a, f_ghz, ms, pmax, hk=None):
    """One round trip of every cavity mode LG_{p,m}(w_m(f), -R), p = 0..pmax, |m| in ms,
    starting at the M1 inner face towards M2: exact Hankel propagation over D, spherical
    mirror sag phase exp(-2iks), hard aperture a at both mirrors, r = 1.
       gamma = <u | round trip | u> / <u|u>,   g = gamma e^{-2ikD}  (smooth in f)
       h2    = power of u inside the M2 aperture after one pass (one-way factor |h|^2)
       left  = 1 - |gamma|^2 (aperture clipping + conversion into other modes)
    The Hankel grids hk[m] can be passed in (they depend on m only).
    Returns {m: dict(g [p], h2 [p], left [p], gouy [p], diff [p])}."""
    k = 2 * np.pi * f_ghz * 1e9 / (C_SI * 1e3)
    w_m, _ = cavity_mode_w(D, R, f_ghz)
    phi = gouy_from_g(1 - D / R)
    r_max = K_RMAX * a
    n = hankel_n(r_max, max(f_ghz, F_MAX_GHZ))
    wrap = lambda v: (v + math.pi) % (2 * math.pi) - math.pi
    out = {}
    for m in sorted(set(abs(int(x)) for x in ms)):
        H = hk[m] if hk is not None and m in hk else Hankel(m, n, r_max)
        r = H.r
        AP = (r <= a).astype(float)
        sag = R - np.sqrt(R ** 2 - np.minimum(r, 0.999 * R) ** 2)
        MP = AP * np.exp(-2j * k * sag)
        U = lg_radial_all(m, pmax, w_m, r, Rc=-R, k=k).T                             # [r, p]
        S = H.scale(U)
        n0 = np.sum(np.abs(S) ** 2, axis=0)
        b = H.prop(S, k, D)
        h2 = np.sum(np.abs(AP[:, None] * b) ** 2, axis=0) / n0
        b = MP[:, None] * b
        c = MP[:, None] * H.prop(b, k, D)
        gam = np.sum(np.conj(S) * c, axis=0) / n0
        g = gam * np.exp(-2j * k * D)
        N = 2 * np.arange(pmax + 1) + m
        gouy = (-np.angle(g)) % (2 * math.pi)
        out[m] = dict(g=g, h2=h2, left=1 - np.abs(gam) ** 2, gouy=gouy,
                      diff=np.array([wrap(gouy[i] - (2 * (N[i] + 1) * phi) % (2 * math.pi))
                                     for i in range(pmax + 1)]))
    return out


def mirror_bb():
    """Broadband mirror of s05: f_ghz and complex r_in, r_out, t, t_rev (Meep, or the TMM
    with the same eps(f) if MIRROR_FROM=tmm)."""
    d = np.load(MIRROR_NPZ)
    src = "tmm" if MIRROR_FROM == "tmm" else "meep"
    return dict(f_ghz=d["f_ghz"], r_in=d[f"r_in_{src}"], r_out=d[f"r_out_{src}"],
                t=d[f"t_{src}"], t_rev=d[f"t_rev_{src}"], src=src)


def interp_c(x_new, x, y):
    """Cubic interpolation of complex samples (real and imaginary parts)."""
    from scipy.interpolate import CubicSpline
    return CubicSpline(x, np.real(y), axis=0)(x_new) + 1j * CubicSpline(x, np.imag(y), axis=0)(x_new)


def fingerprint(kind):
    """Settings that a reusable result depends on (s00_reuse.py compares them)."""
    if kind == "materials":
        return dict(QE_ECUTWFC=QE_ECUTWFC, QE_ECUTRHO=QE_ECUTRHO, PE_CELL_A=PE_CELL_A,
                    PE_VDW=PE_VDW, KDENS_PE=KDENS_PE, KDENS_SI=KDENS_SI, SI_A=SI_A,
                    GAMMA_THZ_PE=GAMMA_THZ_PE, RHO_HDPE=RHO_HDPE, RHO_SI_OHMCM=RHO_SI_OHMCM,
                    EPS_INF_FROM=EPS_INF_FROM)
    if kind == "mirror":
        return dict(FREQ_GHZ=FREQ_GHZ, F_MIN_GHZ=F_MIN_GHZ, F_MAX_GHZ=F_MAX_GHZ,
                    layers=[[m, round(d, 6)] for m, d in mirror_layers()], RES1D_PPL=RES1D_PPL,
                    eps=[[n, round(MATERIALS[n]["eps_inf"], 9), round(MATERIALS[n].get("tan_d", 0), 12)]
                         for n in (MIRROR_HIGH, MIRROR_LOW)])
    if kind == "slab":
        return dict(FREQ_GHZ=FREQ_GHZ, SPP_MAT=SPP_MAT, d=round(spp_thickness_um(1), 6),
                    eps=[round(MATERIALS[SPP_MAT]["eps_inf"], 9)])
    raise KeyError(kind)


def lg_radial_all(m, pmax, w, r, Rc=math.inf, k=None):
    """Radial parts R_pm(r) of LG_{p,m}(w, Rc) for p = 0..pmax at once ([p, r]), by the stable
    recurrence of the normalized Laguerre functions l_p = sqrt(p!/(p+m)!) L_p^m(x), x = 2r^2/w^2:
       l_{p+1} = [(2p+1+m-x) l_p - sqrt(p(p+m)) l_{p-1}] / sqrt((p+1)(p+1+m)),
       R_pm = sqrt(2/pi)/w x^(m/2) e^{-x/2} l_p  (same as lg_radial, int |R|^2 2 pi r dr = 1)."""
    from scipy.special import gammaln
    m = abs(int(m))
    r = np.asarray(r, float)
    x = 2 * r ** 2 / w ** 2
    if m == 0:
        pre = np.sqrt(2 / math.pi) / w * np.exp(-0.5 * x)
    else:
        lx = np.log(np.maximum(x, 1e-300))
        pre = np.sqrt(2 / math.pi) / w * np.exp(0.5 * m * lx - 0.5 * gammaln(m + 1) - 0.5 * x)
    out = np.empty((pmax + 1, len(r)))
    lp_1 = np.zeros_like(x)
    lp = np.ones_like(x)
    out[0] = lp
    for p in range(pmax):
        nxt = ((2 * p + 1 + m - x) * lp - math.sqrt(p * (p + m)) * lp_1) / math.sqrt((p + 1) * (p + 1 + m))
        lp_1, lp = lp, nxt
        out[p + 1] = lp
    out *= pre[None, :]
    if np.isfinite(Rc):
        kk = K0_MM if k is None else k
        return out * np.exp(1j * kk * r ** 2 / (2 * Rc))[None, :]
    return out


# =============================================================================
# THE CAVITY INPUT AT ANY FREQUENCY (s06, s08): source -> arms -> SPPs -> combiner
# =============================================================================
def cavity_input(f_ghz, nr=3000):
    """Content of the merged beam in the cavity modes LG_{p,m}, p = 0..P_MAX_IN, |m| <= M_MAX,
    at the frequencies f (unit source power). The cavity basis imaged back to the plate plane
    is LG_{p,m}(w_b(f), flat) (frequency-independent q), so for arm l
        A_l[f, m, p] = e^{i psi_l} b_m^(l)(f) int R_pm(r; w_b(f)) G_l(r) A(r) 2 pi r dr
    (b: plate content, G_l: Gaussian of arm l with unit power, A: plate aperture R_SPP).
    splitter: a = (1/N) sum_l A_l (amplitude at the cavity port),  P = |a|^2
    ideal   : P = (1/N) sum_l |A_l|^2 (each arm reaches the cavity with all of its power).
    Returns dict(f, m, p, a, A_arm [l, f, m, p], P [f, m, p], P_exact [f], b {l: [f, m]},
                 taum2 {l: [f]}, GA2 {l: [f]})."""
    f = np.atleast_1d(np.asarray(f_ghz, float))
    NF = len(f)
    ms = np.arange(-M_MAX, M_MAX + 1)
    ps = np.arange(P_MAX_IN + 1)
    am = np.arange(M_MAX + 1)
    mi = np.abs(ms)
    r = (np.arange(nr) + 0.5) * R_SPP_MM / nr
    wr = 2 * np.pi * r * (R_SPP_MM / nr)
    b = {l: plate_coeffs(l, f, ms) for l in L_ARMS}
    taum2 = {l: (np.ones(NF) if l == 0 else
                 np.mean(np.abs(facet_tau(spp_facets(l), f)) ** 2, axis=1)) for l in L_ARMS}
    cph = {l: np.exp(1j * arm_phase(l)) for l in L_ARMS}
    A = np.zeros((len(L_ARMS), NF, len(ms), len(ps)), complex)
    GA2 = {l: np.zeros(NF) for l in L_ARMS}
    G = {}
    for i, fi in enumerate(f):
        Bm = np.array([lg_radial_all(m, ps[-1], basis_waist_mm(fi), r) for m in am])     # [m, p, r]
        for j, l in enumerate(L_ARMS):
            w = arm_waist_mm(l, fi)
            g = math.sqrt(2 / math.pi) / w * np.exp(-r ** 2 / w ** 2)
            G[(l, i)] = g
            o = Bm @ (g * wr)                                                          # [|m|, p]
            A[j, i] = cph[l] * b[l][i][:, None] * o[mi, :]
            GA2[l][i] = np.sum(g ** 2 * wr)
    a = A.sum(axis=0) / N_ARMS
    if COMBINER == "ideal":
        P = (np.abs(A) ** 2).sum(axis=0) / N_ARMS
        P_exact = sum(GA2[l][:, None] * np.abs(b[l]) ** 2 for l in L_ARMS).sum(axis=1) / N_ARMS
    else:
        P = np.abs(a) ** 2
        P_exact = np.zeros(NF)
        for i in range(NF):
            fld = sum((cph[l] * b[l][i])[:, None] * G[(l, i)][None, :] for l in L_ARMS) / N_ARMS
            P_exact[i] = np.sum(np.abs(fld) ** 2 * wr[None, :])
    return dict(f=f, m=ms, p=ps, a=a, A_arm=A, P=P, P_exact=P_exact, b=b, taum2=taum2, GA2=GA2)


def carriers():
    """Carrier frequencies of the Fox-Li runs (FREQ_GHZ + j DF_CARRIER inside the band) and
    the window [lo, hi) that each one covers (half way to its neighbours; band edges)."""
    j0 = int(math.floor((F_MIN_GHZ - FREQ_GHZ) / DF_CARRIER_GHZ))
    j1 = int(math.ceil((F_MAX_GHZ - FREQ_GHZ) / DF_CARRIER_GHZ))
    fc = np.array([FREQ_GHZ + j * DF_CARRIER_GHZ for j in range(j0, j1 + 1)])
    fc = fc[(fc >= F_MIN_GHZ - 1e-9) & (fc <= F_MAX_GHZ + 1e-9)]
    lo = np.r_[F_MIN_GHZ, 0.5 * (fc[1:] + fc[:-1])]
    hi = np.r_[0.5 * (fc[1:] + fc[:-1]), F_MAX_GHZ]
    return fc, lo, hi


def input_field(G, coeffs, w, Rc, psi, k, r_cut):
    """2D field sum_pm c_pm e^{i (2p+|m|+1) psi} LG_pm(w, Rc) on the grid G, inside r <= r_cut
    (psi = arg(A + B/q0) of the ABCD path: the Gouy phase of the mode set, e^{-iwt} convention).
    coeffs [m, p] for m = -M_MAX..M_MAX."""
    ms = np.arange(-M_MAX, M_MAX + 1)
    P = coeffs.shape[1] - 1
    r1 = np.linspace(0.0, r_cut, max(2000, int(4 * r_cut / G.dx)))
    TH = np.arctan2(G.Y, G.X)
    E = np.zeros((G.n, G.n), complex)
    inside = G.R <= r_cut
    Rin = G.R[inside]
    THin = TH[inside]
    acc = np.zeros(Rin.shape, complex)
    for j, m in enumerate(ms):
        c = coeffs[j]
        if not np.any(np.abs(c) > 0):
            continue
        Np = 2 * np.arange(P + 1) + abs(m)
        rad = (c * np.exp(1j * (Np + 1) * psi)) @ lg_radial_all(m, P, w, r1, Rc=Rc, k=k)   # [r1]
        acc += (np.interp(Rin, r1, rad.real) + 1j * np.interp(Rin, r1, rad.imag)) * np.exp(1j * m * THin)
    E[inside] = acc
    return E


def input_2d(G, f_ghz, Dz):
    """The merged beam at M1 (incident, before the aperture) on the grid G, by 2D Fourier optics:
    each arm's Gaussian times its staircase plate on a fine grid (PLATE_PPL points per wavelength),
    combined (splitter: one field (1/N) sum; ideal: N fields / sqrt(N)), resampled exactly onto G
    (|k| <= k only), propagated to L1 (exact angular spectrum), thin lens L1, propagated to M1.
    Works at the working frequency (call use_frequency(f) first)."""
    lay, lens = Dz["layout"], Dz["lens"]
    dxf = LAM_MM / knob("PLATE_PPL", 8.0)
    nf = int(math.ceil(2.04 * R_SPP_MM / dxf)) | 1
    xf = (np.arange(nf) - nf // 2) * dxf
    Xf, Yf = np.meshgrid(xf, xf, indexing="ij")
    Rf = np.hypot(Xf, Yf)
    arm = []
    for l in L_ARMS:
        w = arm_waist_mm(l, f_ghz)
        g = math.sqrt(2 / math.pi) / w * np.exp(-Rf ** 2 / w ** 2) * (Rf <= R_SPP_MM)
        arm.append(np.exp(1j * arm_phase(l)) * plate_map(l, f_ghz, Xf, Yf) * g)
    plates = [sum(arm) / N_ARMS] if COMBINER != "ideal" else [e / math.sqrt(N_ARMS) for e in arm]
    P_plates = [float(np.sum(np.abs(e) ** 2)) * dxf ** 2 for e in plates]
    LENS = lens_phase(G, lens["f_mm"])
    out = []
    for Ep in plates:
        Eg = G.from_meep(Ep, xf * 1e3, xf * 1e3)
        Eg = G.prop(Eg, lay["Z_SPP_TO_COMB"] + lay["Z_COMB_TO_LENS"]) * LENS
        out.append(G.prop(Eg, lay["d_LM"]))
    return out, P_plates


def input_grid_n(f_ghz, Dz, n_modes=None):
    """Grid points for the input path + cavity at f: the window holds the cavity (K_WIN x 2a) and
    the beam at L1 (modes up to order N_WIN_IN at 1e-6)."""
    a = Dz["cavity"]["aperture_mm"]
    lam = C_SI * 1e3 / (f_ghz * 1e9)
    zl = Dz["lens"]["z_from_plates_mm"]
    q = complex(zl, ZR_B_MM)
    w_L = math.sqrt(-lam / (math.pi * (1 / q).imag))
    half_in = 1.1 * lg_radius(0, knob("N_WIN_IN", 16, int) if n_modes is None else n_modes, w_L, 1e-6)
    dx = DX_LAM * lam
    return fast_n(max(K_WIN * 2 * a, 2 * half_in) / dx), dx
