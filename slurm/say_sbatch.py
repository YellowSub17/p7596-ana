# Runs with spidroin, controls or PGA data, from the logbook.
# Excludes optical imaging (19-24, 44-49, 144), LaB6 geometry (138-139), darks and "ignore" runs.

RUNS = [
    # # oNBA pump-attenuator scan
    # *range(35, 38),

    # # PGA pH jump
    # *range(51, 56),
    # *range(57, 67),
    # 70,

    # Spidroin 12 mg/ml, no photoacid
    *range(73, 78),
    79,

    # # Spidroin 6 mg/ml + oNBA, pump-probe delays
    # *range(82, 96),
    # *range(102, 117),
    # *range(120, 132),
    # *range(145, 158),

    # Water and acetic acid controls
    # *range(96, 102),
    # 189, 190,
    # 193, 194,
    # 198, 199,
    # *range(256, 263),
    # 265, 266,

    # Spidroin mixing (acetic acid, KP, water)
    *range(159, 174),
    *range(177, 189),
    *range(191, 197),
    *range(220, 233),
    *range(236, 246),
    251,
    *range(253, 256),

    # # 1 mg/ml spidroin in Tris
    # *range(267, 274),
    # 287,
]

for run in RUNS:
    print(f'sbatch slurm_calc_pixel_stats.sh {run}')
    #print(f'sbatch slurm_calc_pulse_stats.sh {run}')
    