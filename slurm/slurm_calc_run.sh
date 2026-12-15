#!/bin/bash
#SBATCH --partition=upex
#SBATCH --time=10:00:00
#SBATCH --output ./sout/%A
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=64

set -e
set -x


unset LD_PRELOAD
source /etc/profile.d/modules.sh

module purge
module load exfel exfel-python openmpi-no-python

source ../venv/bin/activate

echo $(date)

mpirun -n "$SLURM_NTASKS" -- python calc_pixel_stats.py "$@"

python calc_mask.py "$@"

echo $(date)

mpirun -n "$SLURM_NTASKS" -- python calc_pulse_stats.py "$@"
python merge_powder.py "$@"


echo $(date)

