# config.sh -- written by s00_setup.sh on Sat Oct 17 14:00:42 PDT 2026. Every job reads this file.
CONDA_SH="/home/rsara/miniforge3/etc/profile.d/conda.sh"
MEEP_ENV="meep_mpi"
PARTITION="cpu"
NODELIST="DESKTOP-QNIHO3D"            # empty: any node of the partition
NPROC=16                 # MPI ranks for each 3D plate run (s02)
SPP_PARALLEL=1           # plate runs at the same time
SPP_MEM_MB=26624
PY_CPUS=8                # threads for s01, s03-s05
PY_MEM_MB=16000
TIME_SPP="2-00:00:00"
TIME_PY="1-00:00:00"

# ---- physics and numerics: every input of oam_common.py can be set here, e.g.
# export OAM_FREQ_GHZ=273          # carrier frequency
# export OAM_L_LIST="1,2,3,4,5"    # one spiral phase plate per l
# export OAM_TARGET_L=1            # the l the cavity transmits
# export OAM_RES_PPL=27.5          # 3D Meep pixels per wavelength
# export OAM_MIRROR_NH=2           # Si plates per Bragg mirror (finesse)
export HYDRA_LAUNCHER=fork   # MPICH: start ranks locally inside the Slurm job
QE_ENV="sic_env"   # conda env with pw.x, ph.x, phonopy
NPROC_QE=16   # MPI ranks for pw.x / ph.x (s02)
NPOOL=4   # k-point pools for pw.x / ph.x
QE_MEM_MB=16000
TIME_QE="2-00:00:00"
