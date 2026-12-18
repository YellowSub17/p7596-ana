

PROPOSAL_NUM = 7596


EXP_DIR = '/gpfs/exfel/exp/SPB/202501/p007596'


H5OUT_DIR = f'{EXP_DIR}/usr/Shared/h5out'

PIXEL_STATS_DIR = f'{H5OUT_DIR}/pixel_stats'
MASK_DIR = f'{H5OUT_DIR}/mask'
PULSE_STATS_DIR = f'{H5OUT_DIR}/pulse_stats'

SHARED_MASK_FILE = f'{MASK_DIR}/mask_shared.h5'
OLD_MASK_FILE = f'{EXP_DIR}/usr/Shared/mask/mask_hvoff_20250501.h5'


GEOM_FILE = f'{EXP_DIR}/usr/Shared/geom/agipd_p7596_r0139_v10.geom'

PHOTON_EV = 8023.2 

DET_SHAPE = (16, 512, 128)

DET_OFFSET_MM = 123.0










