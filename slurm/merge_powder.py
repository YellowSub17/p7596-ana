import os
import glob
import argparse
import h5py
import numpy as np
import cnst

parser = argparse.ArgumentParser("Merge per-rank pulse_stats files into one pulse_stats file")
parser.add_argument("run", type=int, help='Run number.')
args = parser.parse_args()

prefix = f'{cnst.PULSE_STATS_DIR}/r{args.run:04}_pulse_stats'
rank_files = sorted(glob.glob(f'{prefix}_rank*.h5'))      # zero-padded, so sorts by rank
if not rank_files:
    raise FileNotFoundError(f'No per-rank pulse_stats files found for run {args.run}')

counts = []
n_pulses = None
for fn in rank_files:
    with h5py.File(fn, 'r') as f:
        shp = f['/powders'].shape
        counts.append(shp[0])
        n_pulses = shp[1]
n_total = sum(counts)
print(f'Merging {len(rank_files)} files: {n_total} trains x {n_pulses} pulses x 256 q-bins.')

with h5py.File(f'{prefix}.h5', 'a') as out:
    dpow = out.create_dataset('/powders', shape=(n_total, n_pulses, 256), dtype=np.float32)

    offset = 0
    for fn, n in zip(rank_files, counts):
        if n > 0:
            with h5py.File(fn, 'r') as f:
                dpow[offset:offset + n] = f['/powders'][()]
        offset += n

for fn in rank_files:
    os.remove(fn)
    print(f'Removed {fn}')

print('Merge done.')