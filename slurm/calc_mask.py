import argparse
import h5py
import numpy as np
import cnst
import os
from scipy.ndimage import median_filter

parser = argparse.ArgumentParser("Build a per-run pixel mask.")
parser.add_argument("run", type=int, help='Run number.')
args = parser.parse_args()



if not os.path.exists(f'{cnst.SHARED_MASK_FILE}'):
    panels = np.zeros((16,512,128), dtype=bool)
    panels[0, :, :] = True
    panels[7, 256:, :64] = True
    panels[6, 448:, :] = True
    panels[6, :127, :64] = True
    panels[5, 192:256, 64:] = True
    panels[3, 320:384, 64:] = True
    
    
    # Bars: 2 rows wide, starting at each multiple of 64 inside the module (rows 64..449)
    bar_rows = [64 * k + d for k in range(1, 8) for d in (0, 1)]
    bars = np.zeros((16,512,128), dtype=bool)
    bars[:, bar_rows, :] = True   # axis 1 is the 512-row axis, so this masks whole rows in every module
    
    with h5py.File(f'{cnst.OLD_MASK_FILE}', 'r') as f:
        old_mask = f['/entry_1/data_1/mask'][()]

    old_mask = old_mask >0
    
    with h5py.File(f'{cnst.SHARED_MASK_FILE}', 'w') as f:
        f['/old_im'] = old_mask
        f['/bars_im'] = bars
        f['/panels_im'] = panels



stats_path = f'{cnst.PIXEL_STATS_DIR}/r{args.run:04}_pixel_stats.h5'
has_stats = os.path.exists(stats_path)
if has_stats:
    with h5py.File(stats_path, 'r') as f:
        run_mean_im = f['/mean_im'][:]
        run_vari_im = f['/vari_im'][:]
        n_pulses_per_train = int(f['/n_pulses_per_train'][()])
        n_trains_proc = int(f['/n_trains_proc'][()])
        
    n_pulses = n_pulses_per_train*n_trains_proc
        
    
    if n_pulses == 0:
        raise RuntimeError(f'Run {args.run}: stats file has no pulses.')
    
    
    
    background = median_filter(run_mean_im, size=(1,15,15))
    
    # Dead: non-finite or non-positive mean
    dead = ~np.isfinite(run_mean_im) | (run_mean_im <= 1)
    low = (run_mean_im >= 1) & (run_mean_im < 0.6 * background)
    
    
    
    # Hot test on the residual, per module
    resid = run_mean_im - background
    eps = 1e-12
    med_r = np.nanmedian(resid, axis=(1, 2), keepdims=True)
    mad_r = np.nanmedian(np.abs(resid - med_r), axis=(1, 2), keepdims=True) + eps
    
    hot = np.abs(resid - med_r) > 6 * 1.4826 * mad_r
    
    
    # Noisy: coefficient of variation far from the module's typical value
    cv = np.sqrt(run_vari_im) / (run_mean_im + eps)
    cv_med = np.nanmedian(cv, axis=(1, 2), keepdims=True)
    cv_mad = np.nanmedian(np.abs(cv - cv_med), axis=(1, 2), keepdims=True) + eps
    noisy = np.abs(cv - cv_med) > 6 * 1.4826 * cv_mad

    

with h5py.File(f'{cnst.MASK_DIR}/r{args.run:04}_mask.h5', 'w') as f:
    if has_stats:
        f['/dead_im'] = dead
        f['/low_im'] = low
        f['/hot_im'] = hot
        f['/noisy_im'] = noisy
    f['/panels_im'] = h5py.ExternalLink(cnst.SHARED_MASK_FILE, "/panels_im")
    f['/bars_im'] = h5py.ExternalLink(cnst.SHARED_MASK_FILE, "/bars_im")
    f['/old_im'] = h5py.ExternalLink(cnst.SHARED_MASK_FILE, "/old_im")
    f['/run'] = args.run