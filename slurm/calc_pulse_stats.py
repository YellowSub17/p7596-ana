

import h5py
import numpy as np
import cnst
import argparse
import extra_data
import extra_geom

import time
from pyFAI.integrator.azimuthal import AzimuthalIntegrator



import os
from mpi4py import MPI






if __name__ == '__main__':

    t0  = time.perf_counter()

    mpi_comm = MPI.COMM_WORLD
    mpi_rank = mpi_comm.Get_rank()
    mpi_size = mpi_comm.Get_size()

    if mpi_rank ==0:
        print(f'Running MPI with {mpi_size} rank(s).')

    parser = argparse.ArgumentParser("Calculate the stats of pulses in the run")

    parser.add_argument("run", type=int, help='Run number.')
    


    args = parser.parse_args()


    geom = extra_geom.AGIPD_1MGeometry.from_crystfel_geom(cnst.GEOM_FILE)


    mask_file = f'{cnst.MASK_DIR}/r{args.run:04}_mask.h5'
    if not os.path.exists(mask_file):
        raise FileNotFoundError(f'Mask file not found: {mask_file}')

    with h5py.File(mask_file, 'r') as f:
        mask_panels = f['/panels_im'][()]
        mask_bars = f['/bars_im'][()]
        mask_old = f['/old_im'][()]

    bad_pixels = mask_panels | mask_bars | mask_old
    
        
    #stats_path = f'{cnst.PIXEL_STATS_DIR}/r{args.run:04}_pixel_stats.h5'
    #if not os.path.exists(stats_path):
    #    raise FileNotFoundError(f'Pixel stats file not found: {stats_path}')
    

    run_raw = extra_data.open_run(proposal=cnst.PROPOSAL_NUM, run=args.run, data='raw')
    sel_raw = run_raw.select('SPB_XTD9_XGM/XGM/DOOCS', require_all=True)
    
    dist = ( run_raw.get_run_value('SPB_IRU_AGIPD1M/MOTOR/Z_STEPPER', 'actualPosition') + cnst.DET_OFFSET_MM) /1000
    
    run_proc = extra_data.open_run(proposal=cnst.PROPOSAL_NUM, run=args.run, data='proc')
    sel_proc = run_proc.select('SPB_DET_AGIPD1M-1/DET/*CH0:xtdf', 'image.data', require_all=True)

    run_train_ids = sel_proc.train_ids#[:100]  # TEMPORARY: first 100 trains only
    n_trains = len(run_train_ids)

    n_pulses_per_train = run_proc.detector_info('SPB_DET_AGIPD1M-1/CORR/0CH0:output')['frames_per_train']

    if mpi_rank == 0:
        print(f'Calculating pulses stats for run {args.run} with {n_trains} trains, {n_pulses_per_train} pulses per train.')

    worker_train_ids = np.array_split(run_train_ids, mpi_size)[mpi_rank]

    # Per-rank accumulators, defined on every rank so the collective calls below always work.
    
    #worker_sum_im = np.zeros(cnst.DET_SHAPE)
    #worker_sumsq_im = np.zeros(cnst.DET_SHAPE)


    worker_pulse_inten = np.zeros( (worker_train_ids.size, n_pulses_per_train) )

    
    worker_powders = []
    worker_powder_coords = []



    ai = AzimuthalIntegrator(
            detector=geom.to_pyfai_detector(),
            dist = dist,
            wavelength = (12.3984/ (cnst.PHOTON_EV*1e-3)) *1e-10
            )


    if worker_train_ids.size > 0:

        try:
            print(f'Worker {mpi_rank}: First/Last train id is {worker_train_ids[0]}, {worker_train_ids[-1]}, with {len(worker_train_ids)} trains.')
    
            worker_sel_proc = sel_proc.select_trains(extra_data.by_id[worker_train_ids])
            worker_sel_raw = sel_raw.select_trains(extra_data.by_id[worker_train_ids])
    
            t_loop0 = time.perf_counter()

 
            for i_train, (train_id, train_data_proc) in enumerate(worker_sel_proc.trains()):
        
        
                stack = extra_data.stack_detector_data(train_data_proc, 'image.data') #pulses, modules, fast scan, slow scan 
        
                pulse_inten = np.nanmean(np.where(bad_pixels, np.nan, stack), axis=(1,2,3))
                worker_pulse_inten[i_train, :stack.shape[0]] = pulse_inten
        
        
                for i_pulse, pulse in enumerate(stack):
        
                    qint, I  = ai.integrate1d(
                            pulse.reshape(16*512, 128),
                            npt = 256,
                            polarization_factor=None,
                            unit='q_nm^-1',
                            radial_range = (args.qmin, args.qmax),
                            mask = bad_pixels.reshape(16*512, 128)
                            )
        
                    
                    worker_powders.append(I)
                    worker_powder_coords.append( [train_id, i_pulse] )
        
        
        
        
                if mpi_rank==0 and i_train%10==0:
                    t_loop1 = time.perf_counter() - t_loop0
                    print(f'Loop {i_train} took {round(t_loop1)} seconds.')
                    t_loop0 = time.perf_counter()
        
            
            worker_xgm = np.zeros( worker_train_ids.size )
            for i_train, (train_id, train_data_raw) in enumerate(worker_sel_raw.trains()):
                xgm_val = train_data_raw['SPB_XTD9_XGM/XGM/DOOCS']['pulseEnergy.photonFlux.value']
                worker_xgm[i_train] = xgm_val
                
        except Exception:
            import traceback
            traceback.print_exc()
            mpi_comm.Abort(1)

####VVVV Help here down

    
    run_powders = [] if mpi_rank ==0 else None
    run_powder_coords = [] if mpi_rank ==0 else None



    run_powders_gathered = mpi_comm.gather(worker_powders, root=0)
    run_powder_coords_gathered = mpi_comm.gather(worker_powder_coords, root=0)




    if mpi_rank==0:


    
        run_powders = np.concatenate(run_powders_gathered, axis=0)

 
        run_powder_coords = np.concatenate(run_powder_coords_gathered, axis=0)




        t1 = time.perf_counter() - t0
        print(f'Total calculation time: {round(t1/60, 2)} minutes')

        with h5py.File(f'{cnst.POWDER_DIR}/r{args.run:04}_powder.h5', 'w') as h5out:
            
            h5out['/calc_time'] = round(t1/60,2)

            h5out['/mask'] = bad_pixels

            h5out['/train_ids'] = run_train_ids

            h5out['/n_pulses_per_train'] = n_pulses_per_train
            
            h5out['/run'] = args.run

            h5out['/nq'] = 256
            h5out['/qint'] = qint


            h5out['/powders'] = run_powders



            h5out['/powder_coords'] = run_powder_coords





















