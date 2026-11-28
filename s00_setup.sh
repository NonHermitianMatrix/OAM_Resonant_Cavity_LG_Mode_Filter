#!/bin/bash
# =============================================================================
# s00_setup.sh -- check the environment, get pseudopotentials, write config.sh
#
#   bash s00_setup.sh          check; write config.sh, or add missing keys to it
#   bash s00_setup.sh --force  check, and rewrite config.sh with detected values
#
#   T1  Meep env  : meep (MPI build), numpy, scipy, matplotlib
#   T2  QE env    : pw.x, ph.x, q2r.x, dynmat.x, phonopy, ase, spglib
#   T3  pseudopotentials (GBRV PBE ultrasoft; pslibrary if GBRV is not reachable)
#   T4  Slurm partition / node / memory
#   T5  the size of the Fourier grid of the ring simulation
#   T6  config.sh
# Run it on the login shell (it needs internet for T3), not with sbatch.
# =============================================================================
set -o pipefail
cd "$(dirname "$(readlink -f "$0")")"
FORCE=0; [[ "$1" == "--force" ]] && FORCE=1
ok()  { echo "  [ OK ] $*"; }
bad() { echo "  [FAIL] $*"; FAILS=$((FAILS+1)); }
hdr() { echo; echo "== $*"; }
FAILS=0

[[ -f config.sh ]] && source ./config.sh
CONDA_SH=${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}
MEEP_ENV=${MEEP_ENV:-meep_mpi}
QE_ENV=${QE_ENV:-sic_env}
if [[ -f "$CONDA_SH" ]]; then source "$CONDA_SH"; else bad "no $CONDA_SH"; fi
pyver() { python -c "import $1; print(getattr($1,'__version__','ok'))" 2>/dev/null | grep -v Elapsed | tail -1; }

hdr "T1  Meep environment $MEEP_ENV"
if conda activate "$MEEP_ENV" 2>/dev/null; then
    ok "activated $MEEP_ENV ($(python --version 2>&1))"
    for m in meep numpy scipy matplotlib; do
        v=$(pyver $m); [[ -n "$v" ]] && ok "$m $v" || bad "python module $m missing in $MEEP_ENV"
    done
    NR=$(timeout 180 mpirun -np 2 python -c "import meep as mp; print('RANKS', mp.count_processors())" \
         2>/dev/null | grep -m1 -oE "RANKS [0-9]+" | awk '{print $2}')
    [[ "$NR" == "2" ]] && ok "meep is an MPI build (2 ranks seen)" \
                       || bad "meep MPI test gave '${NR:-nothing}' (need the MPI build of pymeep)"
    SIZE=$(python - <<'EOF' 2>/dev/null
import math, oam_common as C, ls_common as S
# rough s07 estimate: mirrors ~ 3.5 x the largest spot in the ring
w = S.W_B * math.sqrt(1 + (S.U_ARM / S.ZR_B) ** 2)
n = S.odd_fast(C.K_WIN * 2 * 3.5 * w / (C.DX_LAM * S.LAM))
print(f"{S.F0:g} {n} {n*n*16*14/1e9:.1f}")
EOF
)
    conda deactivate
else
    bad "cannot activate $MEEP_ENV"
fi

hdr "T2  Quantum ESPRESSO + Phonopy environment $QE_ENV"
if conda activate "$QE_ENV" 2>/dev/null; then
    ok "activated $QE_ENV"
    for x in pw.x ph.x q2r.x dynmat.x mpirun; do
        p=$(command -v $x); [[ -n "$p" ]] && ok "$x: $p" || bad "$x not found in $QE_ENV"
    done
    QEV=$(timeout 30 bash -c 'echo "" | pw.x 2>&1' | grep -m1 -oE "v\.[0-9.]+[A-Za-z]*")
    echo "        Quantum ESPRESSO ${QEV:-version unknown}"
    for m in numpy matplotlib phonopy ase spglib; do
        v=$(pyver $m); [[ -n "$v" ]] && ok "$m $v" || bad "python module $m missing in $QE_ENV (conda install -c conda-forge $m)"
    done
    conda deactivate
else
    bad "cannot activate $QE_ENV (the env with pw.x and phonopy; set QE_ENV in config.sh)"
fi

hdr "T3  pseudopotentials (PBE) in inputs/pseudo"
mkdir -p inputs/pseudo
declare -A GBRV=([C]=c_pbe_v1.2.uspp.F.UPF [H]=h_pbe_v1.4.uspp.F.UPF [Si]=si_pbe_v1.uspp.F.UPF)
declare -A PSL=([C]=C.pbe-n-rrkjus_psl.1.0.0.UPF [H]=H.pbe-rrkjus_psl.1.0.0.UPF [Si]=Si.pbe-n-rrkjus_psl.1.0.0.UPF)
declare -A USE
for e in C H Si; do
    f=${GBRV[$e]}
    [[ -s inputs/pseudo/$f ]] || curl -fsSL --retry 3 --max-time 120 -o "inputs/pseudo/$f" \
        "https://www.physics.rutgers.edu/gbrv/$f" 2>/dev/null || rm -f "inputs/pseudo/$f"
    if [[ -s inputs/pseudo/$f ]] && grep -q "PP_HEADER\|<UPF" "inputs/pseudo/$f"; then
        USE[$e]=$f; ok "$e: $f (GBRV)"
    else
        f=${PSL[$e]}
        [[ -s inputs/pseudo/$f ]] || curl -fsSL --retry 3 --max-time 120 -o "inputs/pseudo/$f" \
            "https://pseudopotentials.quantum-espresso.org/upf_files/$f" 2>/dev/null || rm -f "inputs/pseudo/$f"
        if [[ -s inputs/pseudo/$f ]]; then USE[$e]=$f; ok "$e: $f (pslibrary)"
        else bad "$e: no pseudopotential -- put a PBE UPF in inputs/pseudo and set OAM_PSEUDO_${e^^}"; fi
    fi
done

hdr "T4  CPU and Slurm"
NCPU=$(nproc)
NCORE=$(lscpu -p=CORE,SOCKET 2>/dev/null | grep -v '^#' | sort -u | wc -l)
(( NCORE > 0 )) || NCORE=$NCPU
MEM_GB=$(free -g | awk '/^Mem:/{print $2}')
echo "        this machine: $(hostname -s), $NCPU logical CPUs, $NCORE physical cores, ${MEM_GB} GB RAM"
PART=""; NODE=""; NODE_CPUS=0; NODE_MEM=0
if command -v sinfo >/dev/null; then
    sinfo -o "        %P %a %D %c %m %N" 2>/dev/null
    for p in cpu $(sinfo -h -o "%P" | tr -d '*' | sort -u); do
        sinfo -h -p "$p" >/dev/null 2>&1 && { PART=$p; break; }
    done
    HN=$(hostname -s)
    if sinfo -h -p "$PART" -N -o "%N" 2>/dev/null | grep -qx "$HN"; then NODE=$HN; fi
    if [[ -n "$NODE" ]]; then
        NODE_CPUS=$(scontrol show node "$NODE" | grep -oE "CPUTot=[0-9]+" | cut -d= -f2)
        NODE_MEM=$(scontrol show node "$NODE" | grep -oE "RealMemory=[0-9]+" | cut -d= -f2)
    else
        NODE_CPUS=$(sinfo -h -p "$PART" -o "%c" | sort -n | head -1)
        NODE_MEM=$(sinfo -h -p "$PART" -o "%m" | sort -n | head -1)
    fi
    ok "partition '$PART', node '${NODE:-any}': ${NODE_CPUS} CPUs, ${NODE_MEM} MB"
else
    bad "no Slurm (sinfo) -- use: bash run_all.sh --local"
    NODE_CPUS=$NCORE; NODE_MEM=$((MEM_GB*1024))
fi

hdr "T5  Fourier grid of the ring simulation (s07)"
read FGHZ NGRID GBGRID <<< "$SIZE"
if [[ -n "$FGHZ" ]]; then
    ok "${FGHZ} GHz; grid ~${NGRID} x ${NGRID} (~${GBGRID} GB)"
else
    bad "could not import oam_common in $MEEP_ENV"
fi
NPROC_DEF=$(( NODE_CPUS >= 16 ? 16 : NODE_CPUS ))
PY_CPUS_DEF=$(( NODE_CPUS >= 8 ? 8 : NODE_CPUS ))
echo "        -> ${PY_CPUS_DEF} threads for the Python steps, ${NPROC_DEF} MPI ranks for QE"

hdr "T6  config.sh"
setkey() {  # setkey KEY VALUE [comment]: add KEY to config.sh if it is not there
    grep -qE "^(export )?$1=" config.sh || echo "$1=$2${3:+   # $3}" >> config.sh
}
if [[ -f config.sh && $FORCE == 0 ]]; then
    ok "config.sh exists: keeping its values, adding missing keys"
else
    echo "# config.sh -- written by s00_setup.sh on $(date). Every job reads this file." > config.sh
fi
setkey CONDA_SH "\"$CONDA_SH\""
setkey MEEP_ENV "\"$MEEP_ENV\"" "conda env with the MPI build of Meep"
setkey QE_ENV "\"$QE_ENV\"" "conda env with pw.x, ph.x, phonopy"
setkey PARTITION "\"$PART\""
setkey NODELIST "\"$NODE\"" "empty: any node of the partition"
setkey NPROC_QE "$NPROC_DEF" "MPI ranks for pw.x / ph.x (s02)"
setkey NPOOL 4 "k-point pools for pw.x / ph.x"
setkey QE_MEM_MB 16000
setkey PY_CPUS "$PY_CPUS_DEF" "threads for the Python steps"
setkey PY_MEM_MB 16000
setkey TIME_QE "\"2-00:00:00\""
setkey TIME_PY "\"1-00:00:00\""
grep -q "HYDRA_LAUNCHER" config.sh || echo 'export HYDRA_LAUNCHER=fork   # MPICH: start ranks locally inside each Slurm job' >> config.sh
for e in C H Si; do
    U=${e^^}
    if [[ -n "${USE[$e]}" && "${USE[$e]}" != "${GBRV[$e]}" ]]; then
        grep -q "OAM_PSEUDO_$U=" config.sh || echo "export OAM_PSEUDO_$U=${USE[$e]}" >> config.sh
    fi
done
grep -q "# ---- physics" config.sh || cat >> config.sh <<'EOF'
# ---- physics and numerics: every input of oam_common.py can be set here, e.g.
# export OAM_FREQ_GHZ=276          # frequency (SPPs, mirrors, simulation)
# export OAM_L_A=1 OAM_L_B=-1      # SPP charges of the two beams
# export OAM_L_TARGET=1            # the l the ring cavity passes
# export OAM_P_BEAM_W=1            # power of each Gaussian beam
# export OAM_W0_MM=5.99            # Gaussian waist at the SPPs
# export OAM_Z_PROP_LAM=150        # free space from the merge to the ring, in wavelengths
# export OAM_ROT_DEG=90            # image rotation per lap (Dove-prism pair)
# export OAM_HR_R=0.999            # reflectivity of the curved ring mirrors
# export OAM_PRISM_T=1.0           # power transmission of the prism pair per lap
# export OAM_LS_COMBINER=splitter  # splitter (50/50) or ideal (lossless)
# export OAM_MAT_SOURCE=dft        # dft (QE + Phonopy) or table (fixed n)
# export OAM_EPS_INF_FROM=dft      # dft, or exp: DFT phonons + measured n at f0
# export OAM_GAMMA_THZ_PE=0.2      # phonon damping of polyethylene (applied)
EOF
ok "config.sh:"
sed 's/^/        /' config.sh
echo
(( FAILS == 0 )) && echo "All checks passed. Next:  bash run_all.sh" \
                 || echo "$FAILS check(s) failed -- see above."
