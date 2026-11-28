# OAM resonant cavity filter: passing l = +1 and rejecting l = −1 at 276 GHz

I wanted to sort 276 GHz beams by orbital angular momentum (OAM) with a resonant cavity that passes a single Laguerre–Gauss (LG) mode, including the sign of its l. An LG mode LG(p, l) has a phase that turns l times around the beam axis and p dark rings in its intensity. The modes +l and −l turn in opposite directions but have the same intensity. My first filter was a two-mirror cavity that passes one mode order N = 2p + |l|. It works because the Gouy phase, an extra phase that a focused mode picks up on each round trip, grows with N in the resonance condition of Wei et al. [1]. However, every term in that condition depends on |l|, so this cavity cannot tell +l from −l. To find a way around this, I asked whether the cavity could be made sensitive to the sign of l. Claude suggested an image rotator inside a ring cavity, made of two Dove prisms or a K-mirror, because a beam e^{ilθ} whose picture is rotated by α picks up the phase e^{−ilα}, which carries the sign of l [2]. A ring is needed since, in a two-mirror cavity, the way back undoes the rotation. I chose two Dove prisms, because each one mirrors the picture and two of them, turned 45° to each other, leave a pure rotation by α = 90° per lap. With α = 90°, the lap phases of l = +1 and l = −1 differ by 2α = 180°, so each sits as far from the other's resonance as possible.

![Setup, checkpoints and the beam at each checkpoint](outputs/figs/s09_setup_diagram.png)

To test the idea, I designed a simulation with two Gaussian beams of 1 W each at 276 GHz (wavelength λ = 1.086 mm). Spiral phase plates (SPPs), HDPE staircases with 18 steps, give one beam l = +1 and the other l = −1. A 50/50 beam splitter then merges them, and the merged beam travels 150 λ (163 mm) to the ring. The ring has a flat input mirror M1, two curved mirrors M2 and M3, a flat output mirror M4 and the prism pair. Together they make six reflections per lap, and the number has to be even because each reflection turns +l into −l. The design step (s06) shapes the ring so that its mode at M1 has the size and curvature of the incoming beam, since then no lens is needed. It chose curved mirrors with a radius of 384 mm, a lap of 556 mm and a Gouy phase of 0.911π per lap, which keeps the other LG modes of the merged beam off resonance.

Since the plates and mirrors set the l content and the losses, I computed the dielectric properties of their materials from first principles. I used density functional theory (DFT) with Quantum ESPRESSO and Phonopy for the dielectric functions of HDPE (plates) and silicon (mirrors). I then used the electromagnetic solver Meep for the M1 and M4 Bragg mirrors, each two 226 µm silicon layers with a 272 µm gap. Before using these results, I compared each with something known. The DFT refractive index of HDPE at 276 GHz, 1.545, is 1.7 % above the measured 1.52. The Meep mirror agreed with a transfer-matrix calculation to 5.3 × 10⁻⁴, and a Meep HDPE slab agreed with its Lorentz model to 3.4 × 10⁻⁴, both from 150 to 500 GHz. Each mirror reflects 97.7 % and transmits 2.3 % at 276 GHz.

Next, I followed the light with exact angular-spectrum propagation and, inside the ring, lap by lap (the Fox–Li method), rotating the field by 90° at the prisms on every lap. A test of the rotation step gave the factor −i for an l = +1 vortex, as e^{−ilα} requires. At the cavity length where l = +1 comes out strongest, the ring transmitted 85.3 % of the l = +1 light and 1.38 × 10⁻⁴ of the l = −1 light, a rejection of 37.9 dB! The transmitted beam carried 0.377 W and was 99.98 % l = +1, while 93.9 % of the reflected 0.475 W was l = −1 light. To check this, I compared it with the standard (Airy) formula of a cavity with these mirrors, which gives 0.911 for a pure LG(0, +1) mode and 1.39 × 10⁻⁴ for LG(0, −1). So the simulated l = −1 transmission agreed with it to 1 %. Comparing the two, Claude noticed that the design step had computed the finesse, which sets how sharp the resonance is, from the power left after one lap instead of its square root. This halved the finesse. After the correction, the finesse is 127 and the line width 4.2 MHz; the simulation itself never used this number. This made me realize that the numbers a design script only prints need the same checks as the simulation results.

The beam radii showed what else the ring removes. From the SPPs to M1, the second-moment radius √(2⟨r²⟩) of the merged beam, which equals w for a Gaussian, grew from 6.0 to 25.3 mm, while the ring mode has a radius of 19.7 mm there. Claude explained that an SPP gives a Gaussian a sharp phase step at its centre, which puts a few percent of the power into wider rings with p > 0 that spread faster. Since √(2⟨r²⟩) weights light by r², this weak, wide light raises the radius strongly. Inside the ring and in the transmitted beam, the radius was 20.7 mm, close to the ring mode. The wide light left with the reflected beam: its l > 0 part was 61.8 mm wide and held 6.1 % of the reflected power. Light in these rings is not resonant, which is consistent with T(+1) = 0.853 being below the 0.911 of a pure mode.

The model leaves out three effects of a real ring: loss in the prisms, astigmatism from curved mirrors hit at an angle, and polarization changes from total internal reflection in the prisms. I aim to add the prism loss first, since a lap of this ring loses only 4.8 % now, and a prism pair that loses as much again would halve the finesse. I would further like to explore other |l|, for which the rotation per lap should be about 90°/|l|.

## How to run

```bash
bash s00_setup.sh      # checks the conda environments (Meep; Quantum ESPRESSO + Phonopy) and config.sh
bash run_all.sh        # submits s01–s10 to Slurm; add --local to run them here
```

* `run_all.sh` first copies Quantum ESPRESSO, Phonopy and Meep results from sibling folders when their settings match. In this run they came from my broadband study, so only s06–s10 ran.
* `--no-reuse` recomputes everything, `--from s06` starts at a step, `--only s08` runs one step.
* `config.sh` holds the settings of my computer (conda environments, Slurm partition).

## Steps

| step | file | what it does |
|---|---|---|
| s00 | `s00_setup.sh`, `s00_reuse.py` | checks the environments; reuses earlier DFT and Meep results |
| s01–s03 | `s01_qe_inputs.py`, `s02_qe.sh`, `s03_phonons_eps.py` | DFT and phonons → dielectric function ε(f) of HDPE and Si |
| s04 | `s04_slab_closed_loop.py` | Meep HDPE slab against its Lorentz model and the analytic slab |
| s05 | `s05_mirror_meep.py` | Meep Bragg mirror r, t against a transfer-matrix calculation |
| s06 | `s06_ring_design.py` | ring geometry, Gouy phase, finesse |
| s07 | `s07_ring_foxli.py` | the simulation: beams → SPPs → merge → 150 λ → ring (Fox–Li) |
| s08 | `s08_figures.py` | intensity, phase, l, power and radius at the checkpoints; cavity scan; summary table |
| s09 | `s09_setup_diagram.py` | setup diagram with the beam at every checkpoint |
| s10 | `s10_beam_widths.py` | radius of beam A, beam B and the merged beam along the whole path |

Shared code: `oam_common.py`, `ls_common.py`. `run_py.sh` runs one step.

## Outputs (`outputs/`)

| file | content |
|---|---|
| `figs/s04_closed_loop.png` | slab check |
| `figs/s05_mirror.png` | mirror r and t: Meep and transfer matrix |
| `figs/s06_ring_design.png` | choice of the ring, radius along the lap, predicted scan |
| `figs/s08_intensity.png`, `figs/s08_phase.png` | intensity and phase at the checkpoints |
| `figs/s08_l_spectra.png` | share of the power in each l at the checkpoints |
| `figs/s08_power.png` | power at the checkpoints |
| `figs/s08_beam_width.png` | radius at the checkpoints and the design curve |
| `figs/s08_cavity_scan.png` | ring output against lap length for l = +1, l = −1 and the rest |
| `figs/s09_setup_diagram.png` | setup diagram |
| `figs/s10_beam_widths.png`, `beam_widths.txt` | radius along the path for beam A, beam B and the merged beam |
| `summary.txt` | power, l content and radius at every checkpoint; T(+1), T(−1), rejection |
| `ring/ring_design.json`, `ring/results.json`, `ring/scan.npz` | design, results, cavity scan |
| `fields/mon_*.npz` | the field at every checkpoint |
| `materials/`, `mirror/` | DFT and Meep results |

## Settings

`export OAM_<NAME>=…` in `config.sh`, then `bash run_all.sh --from s06`.

| name | default | meaning |
|---|---|---|
| `L_A`, `L_B` | 1, −1 | SPP charges of the two beams |
| `L_TARGET` | 1 | the l that the ring passes |
| `P_BEAM_W`, `W0_MM` | 1, 5.99 | power (W) and waist (mm) of each Gaussian beam |
| `Z_PROP_LAM` | 150 | free space from the merge to M1, in wavelengths |
| `ROT_DEG` | 90 | rotation of the picture per lap |
| `HR_R`, `PRISM_T` | 0.999, 1.0 | reflectance of M2 and M3, transmission of the prism pair per lap |
| `LS_COMBINER` | splitter | `splitter` (50/50) or `ideal` (lossless merge) |
| `BASIS_FIT` | opt | ring-mode waist W0/√2 or W0 |
| `Z_AFTER_LAM` | 150 | free space shown after the ring in s10, in wavelengths |

## Model

* Scalar field at one frequency.
* The SPPs and the curved mirrors are thin elements.
* The prisms are an exact rotation of the picture.

## References and credit

1. S. Wei, S. K. Earl, J. Lin, S. S. Kou and X.-C. Yuan, "Active sorting of orbital angular momentum states of light with a cascaded tunable resonator", *Light: Science & Applications* **9**, 10 (2020). https://doi.org/10.1038/s41377-020-0243-x
2. J. Leach, M. J. Padgett, S. M. Barnett, S. Franke-Arnold and J. Courtial, "Measuring the orbital angular momentum of a single photon", *Physical Review Letters* **88**, 257901 (2002). https://doi.org/10.1103/PhysRevLett.88.257901

* Claude (Anthropic's AI assistant) created this repository as numbered steps by selecting and renaming the relevant scripts from my (messy) simulations testing the resonant cavity. It also my Meep script for the staircase SPP and from the structure of my clinochlore THz pipeline. 
* Software: Quantum ESPRESSO 7.0, Phonopy 4.4.0, Meep (MPI build), NumPy, SciPy, Matplotlib.
