#!/bin/bash
# =============================================================================
# run_py.sh <script.py> [args] -- one Python step as a Slurm job (or locally).
#   s01, s03 (QE inputs, Phonopy)      -> conda env QE_ENV
#   s04, s05 (1D Meep), s06-s11        -> conda env MEEP_ENV (Meep steps as 1 MPI rank)
# =============================================================================
#SBATCH --job-name=oam_py
#SBATCH --ntasks=1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$(readlink -f "$0")")}"
source ./config.sh
case "$1" in
    s01*|s03*) ENV=$QE_ENV ;;
    *)         ENV=$MEEP_ENV ;;
esac
if [[ -f "$CONDA_SH" ]]; then source "$CONDA_SH"; conda activate "$ENV"; fi
NT=${SLURM_CPUS_PER_TASK:-${PY_CPUS:-1}}
export OMP_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=$NT MKL_NUM_THREADS=$NT OAM_N_THREADS=$NT
echo "$(date '+%F %T')  start $* on $(hostname -s), env $ENV, $NT threads"
case "$1" in
    s04*|s05*) mpirun -np 1 python -u "$@" ;;
    *)         python -u "$@" ;;
esac
echo "$(date '+%F %T')  end $1"
