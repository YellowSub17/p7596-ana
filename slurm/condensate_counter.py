import extra_geom
import extra_data
import h5py
import cnst

import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d




if __name__ == '__main__':

    t0 = time.perf_counter()

    
    parser = argparse.ArgumentParser("Process the powders in pulses stats to find the condensate hits.")
    parser.add_argument("--test", action='store_true', help='Limit to the first 100 trains for testing')
    parser.add_argument("run", type=int, help='Run number.')
    args = parser.parse_args()

    pulses_stats_file = f'{cnst.PULSE_STATS_DIR}/r{args.run:04}_pulse_stats.h5'
    if not os.path.exists(pulses_stats_file):
        raise FileNotFoundError(f'Pulse stats file not found: {pulses_stats_file}')

    
        
    with h5py.File(pulse_stats, 'r') as f:
        powders = f['/powders'][()]

    norm_q_range = (120, 220)
    peak_q_range = (40,100)

    #normalise the powder patterns over the normalisation (flat high q) region
    powders_norm = powders / np.nansum(powders[:, :, slice(*norm_q_range)], axis=2, keepdims=True)

    
    m = np.nanmedian(powders_norm, axis=0) # median powder patten for every pulse across the trains (101, 256)
    #eg. for every train, collect the value of pulse0, q0. find the median. do that for every pulse and q pair.
    res = powders_norm - m # every powder pattern with the median of that pulse (across the trains) subtracted: residual


##
    ##filtering based on deviation from the median powder pulse (compare across trains to account for cellid)
##
    #median absolute deviation (MAD): what is the median distance of residuals to ??
    sigma = 1.4826 * np.nanmedian(np.abs(res - np.nanmedian(res, axis=0)), axis=0)   # (101, 256) 
    z = res / sigma
    score = np.nanmean(z[:, :, slice(*peak_q_range)], axis=2) # (3000, 101): one score per train and pulse
    med_score = np.nanmedian(score)
    mad_score = 1.4826 * np.nanmedian(np.abs(score - med_score))
    score_threshold = med_score + 5 * mad_score
    score_hits = score > score_threshold                       # (3000, 101) boolean
    print('hits:', int(score_hits.sum()), 'of', score_hits.size, '(after score thresholding)')


    
##
    ##filtering based on the roughness of the powder patterns. noisy (rough) patterns over the normalisation region should be excluded
##
    pulse_roughness = np.sqrt(np.nanmean((res[:, :, slice(*norm_q_range)] - uniform_filter1d(res[:, :, slice(*norm_q_range)], 5, axis=2))**2, axis=2)) ## how rough is the pulse in the norm region? (3000, 101)

    #most pulses are not rough, so we can take anything above the threshold.
    roughness_thesh = np.nanmedian(pulse_roughness) + 1*np.nanmedian(pulse_roughness)
    
    smooth_pulses = pulse_roughness < roughness_thesh
    
    #hits = np.logical_and(hits,  smooth_pulses)
    print('hits:', int(hits.sum()), 'of', hits.size, '(after rough test)')

    
    


    

    
        
    
        

    
    

    