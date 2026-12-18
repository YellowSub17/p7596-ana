
from pathlib import Path
import h5py
import cnst

EXP_DIR = f'/gpfs/exfel/exp/SPB/202501/p{cnst.PROPOSAL_NUM}'

H5OUT_DIR = f'{EXP_DIR}/usr/Shared/h5out'



def h5_path(kind, run, suffix=None) -> Path:
    if suffix is None:
        return Path(H5OUT_DIR) / kind / f'r{run:04}_{kind}.h5'
    else:
        return Path(H5OUT_DIR) / kind / f'r{run:04}_{kind}_{suffix}.h5'

def open_h5(kind, run, suffix=None, mode='r'):
    path = h5_path(kind, run, suffix=suffix)
    if mode =='r' and not path.exists():
        raise FileNotFoundError(f'No file found: {path}')
    return h5py.File(path, mode)





# PIXEL_STATS_DIR = f'{H5OUT_DIR}/pixel_stats'
# MASK_DIR = f'{H5OUT_DIR}/mask'
# PULSE_STATS_DIR = f'{H5OUT_DIR}/pulse_stats'

GEOM_FILE = f'{EXP_DIR}/usr/Shared/geom/agipd_p7596_r0139_v10.geom'




