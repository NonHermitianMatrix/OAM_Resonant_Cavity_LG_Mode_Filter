#!/bin/bash
# =============================================================================
# s02_qe.sh [mat] -- Quantum ESPRESSO chain for one wall material
#                    (s02-s05 of the clinochlore chain in one job):
#   pw.x relax (pe only: atoms in the fixed experimental cell)
#   pw.x scf   (conv_thr 1e-12, ground state for DFPT)
#   ph.x       DFPT at Gamma with the electric field: force constants, Z*, eps_inf
#   q2r.x      force constants for Phonopy;  dynmat.x  sum rules, IR, reference modes
# Every stage that already finished is skipped; ph.x restarts with recover = .true.
# As a Slurm array job, task i runs material i of "pe si".
# =============================================================================
#SBATCH --job-name=oam_s02
#SBATCH --cpus-per-task=1
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$(readlink -f "$0")")}"
ROOT=$PWD
source ./config.sh
if [[ -f "$CONDA_SH" ]]; then source "$CONDA_SH"; conda activate "$QE_ENV"; fi
export OMP_NUM_THREADS=1
MATS=(pe si)
MAT=${1:-${MATS[${SLURM_ARRAY_TASK_ID:-0}]}}
NP=${SLURM_NTASKS:-${NPROC_QE:-16}}
NK=${NPOOL:-4}
RUN="mpirun ${MPIRUN_EXTRA:-} -np $NP"
cd "outputs/qe/$MAT"
echo "$(date '+%F %T')  QE chain for '$MAT': $NP MPI ranks, $NK pools, $(hostname -s)"

done_ok() { [[ -f "$1" ]] && grep -q "JOB DONE" "$1"; }

# ---- relax ------------------------------------------------------------------
if [[ -f relax.in ]]; then
    if done_ok relax.out && grep -q "End of BFGS Geometry Optimization" relax.out; then
        echo "relax: done before"
    else
        echo "$(date '+%T') pw.x relax"
        $RUN pw.x -nk "$NK" -in relax.in > relax.out || true
        grep -q "End of BFGS Geometry Optimization" relax.out \
            || { echo "ERROR: relax did not converge -- see outputs/qe/$MAT/relax.out"; exit 1; }
        grep -E "^!|Total force" relax.out | tail -2
    fi
    python "$ROOT/s01_qe_inputs.py" --scf "$MAT"
fi

# ---- scf --------------------------------------------------------------------
if done_ok scf.out && grep -q "convergence has been achieved" scf.out; then
    echo "scf: done before"
else
    echo "$(date '+%T') pw.x scf"
    $RUN pw.x -nk "$NK" -in scf.in > scf.out
    grep -q "convergence has been achieved" scf.out || { echo "ERROR: scf not converged"; exit 1; }
    grep -E "highest occupied|^!" scf.out | tail -2
fi

# ---- ph.x -------------------------------------------------------------------
if [[ -f "$MAT.dyn1" ]] && grep -q "Dielectric Tensor" "$MAT.dyn1"; then
    echo "ph.x: done before"
else
    REC=".false."
    if [[ -d tmp/_ph0 && -f ph.out ]]; then REC=".true."; mv ph.out "ph.out.$(date +%s)"; fi
    sed "s/RECOVER/$REC/" ph.in > ph_run.in
    echo "$(date '+%T') ph.x (recover = $REC)"
    $RUN ph.x -nk "$NK" -in ph_run.in > ph.out
    grep -q "JOB DONE" ph.out || { echo "ERROR: ph.x did not finish -- see outputs/qe/$MAT/ph.out"; exit 1; }
    grep -q "Dielectric Tensor" "$MAT.dyn1" || { echo "ERROR: no dielectric tensor in $MAT.dyn1"; exit 1; }
fi
grep -A4 "Dielectric constant in cartesian axis" ph.out | head -5 || true

# ---- q2r.x, dynmat.x ----------------------------------------------------------
q2r.x < q2r.in > q2r.out
[[ -f "$MAT.fc" ]] || { echo "ERROR: q2r.x did not write $MAT.fc"; exit 1; }
dynmat.x < dynmat.in > dynmat.out
echo "$(date '+%F %T')  done: outputs/qe/$MAT/{$MAT.dyn1, $MAT.fc, dynmat.out}"
