import h5py
import numpy as np
import cnst
import argparse
import extra_data
import time
from mpi4py import MPI


if __name__ == '__main__':

    t0 = time.perf_counter()

    mpi_comm = MPI.COMM_WORLD
    mpi_rank = mpi_comm.Get_rank()
    mpi_size = mpi_comm.Get_size()


    parser = argparse.ArgumentParser("")
    parser.add_argument("run", type=int, help='Run number.')
    args = parser.parse_args()


    run_proc = extra_data.open_run(proposal=cnst.PROPOSAL_NUM, run=args.run, data='proc')
    sel_proc = run_proc.select('SPB_DET_AGIPD1M-1/DET/*CH0:xtdf', 'image.data', require_all=True)

    
    

    run_train_ids = sel_proc.train_ids#[:100]  # TEMPORARY: first 100 trains only
    n_trains = len(run_train_ids)

    n_pulses_per_train = run_proc.detector_info('SPB_DET_AGIPD1M-1/CORR/0CH0:output')['frames_per_train']

    if mpi_rank == 0:
        print(f'Calculating average for run {args.run} with {n_trains} trains, {n_pulses_per_train} pulses per train.')

    worker_train_ids = np.array_split(run_train_ids, mpi_size)[mpi_rank]

    # Per-rank accumulators, defined on every rank so the collective calls below always work.
    
    worker_sum_im = np.zeros(cnst.DET_SHAPE)
    worker_sumsq_im = np.zeros(cnst.DET_SHAPE)

    worker_n_pulses = 0
    worker_n_nonfinite = 0

  

    if worker_train_ids.size > 0:

        try:
            print(f'Worker {mpi_rank}: First/Last train id is {worker_train_ids[0]}, {worker_train_ids[-1]}, with {len(worker_train_ids)} trains.')
    
            worker_sel_proc = sel_proc.select_trains(extra_data.by_id[worker_train_ids])
            
    
            t_loop0 = time.perf_counter()
    
            for i_train, (train_id, train_data_proc) in enumerate(worker_sel_proc.trains()):

    
                stack = extra_data.stack_detector_data(train_data_proc, 'image.data') # pulses, modules, fast scan, slow scan
    
    
                worker_sum_im += np.sum( stack, axis=0, dtype=np.float64)
                worker_sumsq_im += np.sum(np.square(stack, dtype=np.float64), axis=0)
                worker_n_pulses += stack.shape[0]
                worker_n_nonfinite += np.count_nonzero(~np.isfinite(stack))
    
    
    
                if mpi_rank == 0 and i_train % 10 == 0:
                    t_loop1 = time.perf_counter() - t_loop0
                    print(f'Loop {i_train} took {round(t_loop1)} seconds.')
                    t_loop0 = time.perf_counter()

        except Exception:
            import traceback
            traceback.print_exc()
            mpi_comm.Abort(1)

    else:
        print(f'Worker {mpi_rank}: no trains assigned, contributing zeros.')

    if mpi_rank == 0:
        print('Starting reduction.')
        
    # Sum and sum-of-squares reductions (float64 buffers, inferred MPI type)
    run_sum_im = np.zeros(cnst.DET_SHAPE) if mpi_rank == 0 else None
    run_sumsq_im = np.zeros(cnst.DET_SHAPE) if mpi_rank == 0 else None

    mpi_comm.Reduce(worker_sum_im, run_sum_im, op=MPI.SUM, root=0)
    mpi_comm.Reduce(worker_sumsq_im, run_sumsq_im, op=MPI.SUM, root=0)
    
    n_pulses_total = mpi_comm.reduce(worker_n_pulses, op=MPI.SUM, root=0)
    n_nonfinite_total = mpi_comm.reduce(worker_n_nonfinite, op=MPI.SUM, root=0)
    

    if mpi_rank == 0:
        # Mean over all pulses in the run, per pixel
        print('Reduction finished. Calculating statistics from run.')

        if n_pulses_total==0:
            raise RuntimeError(f'Run {args.run}: no pulses were processed.')
        run_mean_im = run_sum_im / n_pulses_total

        # Population variance (ddof=0), clamped to avoid tiny negative values from roundoff
        run_vari_im = np.maximum(run_sumsq_im / n_pulses_total - run_mean_im ** 2, 0)


        t1 = time.perf_counter() - t0
        print(f'Total calculation time: {round(t1/60, 2)} minutes')

        with h5py.File(f'{cnst.H5OUT_DIR}/pixel_stats/r{args.run:04}_pixel_stats.h5', 'w') as h5out:
            h5out['/calc_time_min'] = round(t1/60, 2)

            h5out['/mean_im'] = run_mean_im
            h5out['/sum_im'] = run_sum_im
            h5out['/sumsq_im'] = run_sumsq_im
            h5out['/vari_im'] = run_vari_im
            h5out['/n_nonfinite'] = n_nonfinite_total
            

            h5out['/train_ids'] = run_train_ids

            h5out['/n_pulses_per_train'] = n_pulses_per_train
            h5out['/n_trains'] = n_trains
            h5out['/n_pulses'] = n_pulses_total
            h5out['/run'] = args.run
