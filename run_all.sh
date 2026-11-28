#!/bin/bash
# =============================================================================
# run_all.sh -- l-sign filter at 276 GHz: two Gaussian beams -> SPP l = +1 and l = -1 ->
#   50/50 merge -> 150 lambda -> ring cavity with a Dove-prism image rotator -> passes l = +1.
#
#   bash run_all.sh                 reuse QE/Phonopy/Meep results that fit, submit the rest to Slurm
#   bash run_all.sh --no-reuse      recompute everything
#   bash run_all.sh --from s06      start at s06
#   bash run_all.sh --only s08      one step
#   bash run_all.sh --local         run here, without Slurm
#
#   s00r reuse      QE/Phonopy materials + Meep mirror of earlier runs, if they fit     seconds
#   s01-s03         QE + Phonopy -> eps(f) of HDPE (plates) and Si (mirrors)             ~1 h (if not reused)
#   s04  Meep 1D    HDPE slab check                                                      ~1 min
#   s05  Meep 1D    Bragg mirror r, t (M1 and M4 of the ring)                            ~4 min
#   s06  design     ring cavity: geometry, Gouy phase, mode matched to the beam           seconds
#   s07  simulation beams -> SPPs -> merge -> 150 lambda -> ring (Fox-Li), checkpoints    ~5 min
#   s08  figures    intensity, phase, l, power, width at the checkpoints; cavity scan     ~1 min
#   s09  figure     setup diagram with the beam at every checkpoint                       seconds
#   s10  figure     beam radius of beam A, beam B and the merged beam along the path      ~1 min
# =============================================================================
set -eo pipefail
cd "$(dirname "$(readlink -f "$0")")"
[[ -f config.sh ]] || { echo "config.sh missing -- run:  bash s00_setup.sh"; exit 1; }
source ./config.sh
mkdir -p logs outputs

FROM=s01; ONLY=""; LOCAL=0; REUSE=1
while [[ $# -gt 0 ]]; do
    case "$1" in
        --from)     FROM=$2; shift 2 ;;
        --only)     ONLY=$2; shift 2 ;;
        --local)    LOCAL=1; shift ;;
        --no-reuse) REUSE=0; shift ;;
        *) echo "unknown option $1"; exit 1 ;;
    esac
done
if [[ -f "$CONDA_SH" ]]; then source "$CONDA_SH"; conda activate "$MEEP_ENV"; fi
export OAM_REUSE=$REUSE

SKIP=""
if [[ -z "$ONLY" && "$FROM" == "s01" ]]; then
    python s00_reuse.py | tee logs/s00_reuse.log
    SKIP=$(cat outputs/reuse_skip.txt 2>/dev/null || true)
fi
ORDER="s01 s02 s03 s04 s05 s06 s07 s08 s09 s10"
want() {
    if [[ -n "$ONLY" ]]; then [[ "$1" == "$ONLY" ]]; return; fi
    [[ " $SKIP " == *" $1 "* ]] && return 1
    local s; for s in $ORDER; do [[ "$s" == "$FROM" ]] && return 0; [[ "$s" == "$1" ]] && return 1; done
    return 0
}

if (( LOCAL )); then
    want s01 && bash run_py.sh s01_qe_inputs.py | tee logs/s01.log
    if want s02; then for M in pe si; do bash s02_qe.sh "$M" | tee "logs/s02_$M.log"; done; fi
    for s in s03_phonons_eps s04_slab_closed_loop s05_mirror_meep s06_ring_design s07_ring_foxli s08_figures s09_setup_diagram s10_beam_widths; do
        want "${s:0:3}" && bash run_py.sh "$s.py" | tee "logs/${s:0:3}.log"
    done
    exit 0
fi

COMMON="--parsable --partition=$PARTITION ${NODELIST:+--nodelist=$NODELIST}"
PYOPT="$COMMON --ntasks=1 --cpus-per-task=$PY_CPUS --mem=$PY_MEM_MB --time=$TIME_PY"
ONEOPT="$COMMON --ntasks=1 --cpus-per-task=1 --mem=8000 --time=$TIME_PY"
dep() { local a=() j; for j in "$@"; do [[ -n "$j" ]] && a+=("$j"); done
        (( ${#a[@]} )) && echo "--dependency=afterok:$(IFS=:; echo "${a[*]}")" || true; }
J1=""; J2=""; J3=""; J4=""; J5=""; J6=""; J7=""; J8=""
if want s01; then J1=$(sbatch $ONEOPT --job-name=ls_s01 run_py.sh s01_qe_inputs.py); echo "s01 QE inputs           job $J1"; fi
if want s02; then J2=$(sbatch $COMMON --ntasks=$NPROC_QE --mem=$QE_MEM_MB --time=$TIME_QE $(dep "$J1") \
                       --array=0-1%1 --job-name=ls_s02 s02_qe.sh); echo "s02 QE                  job $J2"; fi
if want s03; then J3=$(sbatch $ONEOPT $(dep "$J2") --job-name=ls_s03 run_py.sh s03_phonons_eps.py); echo "s03 phonons -> eps      job $J3"; fi
if want s04; then J4=$(sbatch $ONEOPT $(dep "$J3") --job-name=ls_s04 run_py.sh s04_slab_closed_loop.py); echo "s04 Meep slab check     job $J4"; fi
if want s05; then J5=$(sbatch $ONEOPT $(dep "$J3") --job-name=ls_s05 run_py.sh s05_mirror_meep.py); echo "s05 Meep mirror         job $J5"; fi
if want s06; then J6=$(sbatch $PYOPT $(dep "$J3" "$J5") --job-name=ls_s06 run_py.sh s06_ring_design.py); echo "s06 ring design         job $J6"; fi
if want s07; then J7=$(sbatch $PYOPT $(dep "$J6") --job-name=ls_s07 run_py.sh s07_ring_foxli.py); echo "s07 simulation          job $J7"; fi
if want s08; then J8=$(sbatch $PYOPT $(dep "$J7") --job-name=ls_s08 run_py.sh s08_figures.py); echo "s08 figures             job $J8"; fi
if want s09; then J9=$(sbatch $PYOPT $(dep "$J7") --job-name=ls_s09 run_py.sh s09_setup_diagram.py); echo "s09 setup diagram       job $J9"; fi
if want s10; then J10=$(sbatch $PYOPT $(dep "$J7") --job-name=ls_s10 run_py.sh s10_beam_widths.py); echo "s10 beam widths         job $J10"; fi
echo
echo "Watch:   squeue -u \$USER        Logs:  ls -t logs | head"
echo "Results: outputs/summary.txt and outputs/figs/"
