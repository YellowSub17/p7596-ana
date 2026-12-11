#!/bin/bash
#SBATCH --partition=allcpu
#SBATCH --time=10:00:00
#SBATCH --output ./sout/%A
#SBATCH --ntasks=32

set -e

unset LD_PRELOAD
source /etc/profile.d/modules.sh

module purge
module load exfel exfel-python openmpi-no-python

source ../venv/bin/activate

echo $(date)

echo "$@"
mpirun -n "$SLURM_NTASKS" -- python calc_pixel_stats.py "$@"
python calc_mask.py "$@"

echo $(date)

