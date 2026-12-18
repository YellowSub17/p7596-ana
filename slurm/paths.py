
from pathlib import Path
import h5py


EXP_DIR = '/gpfs/exfel/exp/SPB/202501/p007596'

H5OUT_DIR = f'{EXP_DIR}/usr/Shared/h5out'

PIXEL_STATS_DIR = f'{H5OUT_DIR}/pixel_stats'
MASK_DIR = f'{H5OUT_DIR}/mask'
PULSE_STATS_DIR = f'{H5OUT_DIR}/pulse_stats'

SHARED_MASK_FILE = f'{MASK_DIR}/mask_shared.h5'
OLD_MASK_FILE = f'{EXP_DIR}/usr/Shared/mask/mask_hvoff_20250501.h5'


GEOM_FILE = f'{EXP_DIR}/usr/Shared/geom/agipd_p7596_r0139_v10.geom'


def pixel_stats_file(run: int) -> Path:
    return Path(PIXEL_STATS_DIR) / f'r{run:04}_pixel_stats.h5'

def open_pixel_stats(run: int, mode='r'):
    f = pixel_stats_file(run)
    if mode == 'r' and not f.exists():
        raise FileNotFoundError(f'No pixel stats file found: {f}')
    return h5py.File(f, mode)

def mask_file(shared: bool = True) -> Path:
    """Shared mask by default; pass shared=False for the old HV-off mask."""
    return Path(SHARED_MASK_FILE if shared else OLD_MASK_FILE)

def open_mask(shared: bool = True):
    f = mask_file(shared)
    if not f.exists():
        raise FileNotFoundError(f'No mask file found: {f}')
    return h5py.File(f, 'r')





def pulse_stats_file(run:int) -> Path:
    return Path(PULSE_STATS_DIR)/ f'r{run:04}_pulse_stats.h5'

def open_pulse_stats(run:int, mode='r'):
    f = pulse_stats_file(run)
    if mode =='r' and not f.exists():
        raise FileNotFoundError(f'No pulse stats file found: {f}')
    return h5py.File(f,mode)


