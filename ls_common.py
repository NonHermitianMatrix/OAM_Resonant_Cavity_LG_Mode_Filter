#!/usr/bin/env python
"""
ls_common.py -- inputs and helpers of the l-sign filter (on top of oam_common.py).

Setup at f0 = FREQ_GHZ (276 GHz):
  two Gaussian beams of equal power -> SPP l = +1 (beam A) and SPP l = -1 (beam B)
  -> 50/50 beam splitter merges them -> 150 lambda of free space -> ring cavity
  ring cavity: M1 (input, flat Bragg mirror) -> M2 (curved) -> M3 (curved) -> M4 (output, flat
  Bragg mirror) -> two Dove prisms (rotate the picture by ROT_DEG per lap) -> back to M1.
  Rotating a beam e^{il theta} by alpha gives it the phase -l alpha, so l = +1 and l = -1
  resonate at different cavity lengths: the cavity passes l = +1 and reflects l = -1.

Every number below can be changed with export OAM_<NAME>=value.
"""
import math
import os

import numpy as np

import oam_common as C

knob = C.knob
F0 = C.FREQ_GHZ                     # 276 GHz
LAM = C.LAM0_MM                     # 1.086 mm
K0 = C.K00_MM
# --- the two beams -------------------------------------------------------------------
L_A = knob("L_A", 1, int)           # SPP charge of beam A
L_B = knob("L_B", -1, int)          # SPP charge of beam B
L_T = knob("L_TARGET", 1, int)      # the l the ring cavity passes
P_BEAM_W = knob("P_BEAM_W", 1.0)    # power of each Gaussian beam
W0_MM = knob("W0_MM", math.sqrt(2.0) * 12.7 / 3)   # Gaussian waist at the SPPs (5.99 mm)
R_PLATE_MM = knob("R_PLATE_MM", 25.4)              # SPP radius
COMBINER = os.environ.get("OAM_LS_COMBINER", "splitter")   # splitter: 50/50 beam splitter
                                                   # (half leaves by its other port); ideal: lossless
# --- free space and ring cavity --------------------------------------------------------
Z_PROP_LAM = knob("Z_PROP_LAM", 150.0)   # merged beam -> M1
ROT_DEG = knob("ROT_DEG", 90.0)          # picture rotation per lap (prism pair at angle ROT/2)
BASIS_FIT = os.environ.get("OAM_BASIS_FIT", "opt")  # cavity mode waist: opt = W0/sqrt(2) (most of
                                                   # Gaussian x e^{i theta} in LG(0,1)); same = W0
HR_R = knob("HR_R", 0.999)               # power reflectivity of the curved mirrors M2, M3
PRISM_T = knob("PRISM_T", 1.0)           # power transmission of the prism pair per lap
GAP_LAM = knob("GAP_LAM", 20.0)          # M1 -> M2 and M3 -> M4 gaps beyond the 150 lambda
LMAX_SPEC = 8                            # l range of the spectra: -8..8
# --- derived --------------------------------------------------------------------------
Z_PROP = Z_PROP_LAM * LAM
W_B = W0_MM / math.sqrt(2.0) if BASIS_FIT == "opt" else W0_MM   # cavity mode waist
ZR_B = math.pi * W_B ** 2 / LAM
U_ARM = Z_PROP + GAP_LAM * LAM           # waist (prisms) -> curved mirror
D_RING = os.path.join(C.OUT, "ring")
RING_JSON = os.path.join(D_RING, "ring_design.json")


def ensure_dirs():
    C.ensure_dirs()
    os.makedirs(D_RING, exist_ok=True)


def odd_fast(nmin):
    """Smallest odd n >= nmin with prime factors 3, 5, 7 only (odd: the grid is symmetric
    about the axis, so a 90 degree rotation is an exact index permutation)."""
    n = int(math.ceil(nmin)) | 1
    while True:
        m = n
        for p in (3, 5, 7):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 2


def rotate(E, deg, G=None):
    """Rotate the picture by +deg (anticlockwise, x towards y): E'(x, y) = E(R(-deg)(x, y)),
    so e^{il theta} -> e^{-il deg} e^{il theta}. Multiples of 90 deg are exact (np.rot90 on
    the symmetric grid, k = 1 is +90 deg); other angles use cubic interpolation."""
    k = deg / 90.0
    if abs(k - round(k)) < 1e-9:
        return np.rot90(E, k=int(round(k)) % 4)
    from scipy.ndimage import map_coordinates
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    xs = G.X * c + G.Y * s
    ys = -G.X * s + G.Y * c
    co = np.array([xs / G.dx + G.n // 2, ys / G.dx + G.n // 2])
    return (map_coordinates(E.real, co, order=3, mode="constant")
            + 1j * map_coordinates(E.imag, co, order=3, mode="constant"))


def gaussian(X, Y, w, P_W):
    """Gaussian beam of power P_W (W), waist w (mm), flat phase, field in V/m."""
    amp = math.sqrt(P_W / (0.5 * C.EPS0_SI * C.C_SI * 1e-6))
    return amp * math.sqrt(2 / math.pi) / w * np.exp(-(X ** 2 + Y ** 2) / w ** 2)


def lap_matrix(f, a, u):
    """ABCD of one lap of the ring from the waist (middle of the long arm, at the prisms):
    u to M2 (lens f), a to M3 (lens f), u back to the waist."""
    Fd = lambda d: np.array([[1.0, d], [0.0, 1.0]])
    L = np.array([[1.0, 0.0], [-1.0 / f, 1.0]])
    return Fd(u) @ L @ Fd(a) @ L @ Fd(u)


def ring_family(u, zR, a_min, n=6000):
    """All rings with the mode waist zR at the prisms (middle of the long arm 2u): for each
    curved-mirror focal length f the short arm is a = f(1 - g), g = (f^2 - u^2 - zR^2)/((f-u)^2 + zR^2).
    Returns arrays f, a, psi (Gouy phase per lap, 0..2 pi) of the stable ones with a > a_min."""
    fs = np.geomspace(0.03 * u, 30 * u, n)
    g = (fs ** 2 - u ** 2 - zR ** 2) / ((fs - u) ** 2 + zR ** 2)
    a = fs * (1 - g)
    out = []
    for f, aa in zip(fs, a):
        if aa <= a_min:
            continue
        M = lap_matrix(f, aa, u)
        A, B, Cc = M[0, 0], M[0, 1], M[1, 0]
        if abs(A) >= 0.999 or -B / Cc <= 0:
            continue
        z = math.sqrt(-B / Cc)
        out.append((f, aa, math.atan2(B / z, A) % (2 * math.pi)))
    o = np.array(out)
    return o[:, 0], o[:, 1], o[:, 2]


def q_along_lap(f, a, u, z0=0.0, npts=400):
    """Beam parameter q along one lap starting at the waist (q = i zR): positions (mm along the
    lap from the waist) and q. Elements: waist -> u -> M2 -> a -> M3 -> u -> waist."""
    zs, qs = [], []
    q = complex(0, ZR_B)
    s0 = 0.0
    for seg, lens in ((u, True), (a, True), (u, False)):
        for t in np.linspace(0, seg, npts):
            zs.append(s0 + t)
            qs.append(q + t)
        q = q + seg
        if lens:
            q = 1 / (1 / q - 1 / f)
        s0 += seg
    return np.array(zs), np.array(qs)


def w_of_q(q):
    return math.sqrt(-LAM / (math.pi * (1 / q).imag))


def second_moment_radius(E, x):
    """Beam radius from the second moment: w = sqrt(2 <r^2>) about the intensity centroid
    (= w for LG00, w sqrt(|l|+1) for LG(0,l))."""
    I = np.abs(E) ** 2
    X, Y = np.meshgrid(x, x, indexing="ij")
    s = I.sum()
    if s <= 0:
        return 0.0
    xc, yc = (I * X).sum() / s, (I * Y).sum() / s
    return float(math.sqrt(2 * ((I * ((X - xc) ** 2 + (Y - yc) ** 2)).sum() / s)))
