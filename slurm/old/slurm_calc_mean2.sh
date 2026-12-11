#!/bin/bash
#SBATCH --partition=allcpu
#SBATCH --time=10:00:00
#SBATCH --output ./sout/%A


unset LD_PRELOAD
source /etc/profile.d/modules.sh

module purge 
module load exfel exfel-python openmpi-no-python
source /home/patricka/p7596/usr/Shared/patricka/p7596-ana/venv/bin/activate

echo $(date)

echo "$@"

mpirun -n 24 -- python calc_mean2.py $@

echo $(date)

