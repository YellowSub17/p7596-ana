import h5py
import numpy as np
import cnst, paths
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
    parser.add_argument("--test", action='store_true', help='Limit to the first 100 trains for testing')
    args = parser.parse_args()


    run_raw = extra_data.open_run(proposal=cnst.PROPOSAL_NUM, run=args.run, data='raw')
    run_proc = extra_data.open_run(proposal=cnst.PROPOSAL_NUM, run=args.run, data='proc')
    sel_proc = run_proc.select('SPB_DET_AGIPD1M-1/DET/*CH0:xtdf', 'image.data', require_all=True)

    if args.test:
        raw_train_ids = run_raw.train_ids[:100]
        proc_train_ids = run_proc.train_ids[:100]
    else:
        raw_train_ids = run_raw.train_ids
        proc_train_ids = run_proc.train_ids


    n_trains_raw = len(raw_train_ids)
    n_trains_proc = len(proc_train_ids)

    n_pulses_per_train = run_proc.detector_info('SPB_DET_AGIPD1M-1/CORR/0CH0:output')['frames_per_train']

    if mpi_rank == 0:
        print(f'Calculating average for run {args.run} with {n_trains_raw} raw trains ({n_trains_proc} proc trains), '
              f'{n_pulses_per_train} pulses per train.')

    worker_raw_train_ids = np.array_split(raw_train_ids, mpi_size)[mpi_rank]
    worker_proc_train_ids = np.intersect1d(worker_raw_train_ids, proc_train_ids)

    # Per-rank accumulators, defined on every rank so the collective calls below always work.
    worker_sum_im = np.zeros(cnst.DET_SHAPE)
    worker_sumsq_im = np.zeros(cnst.DET_SHAPE)
    worker_train_in_proc = np.zeros(len(worker_raw_train_ids), dtype=bool)

    if worker_proc_train_ids.size > 0:

        try:
            print(f'Worker {mpi_rank}: First/Last proc train id is {worker_proc_train_ids[0]}, {worker_proc_train_ids[-1]}, '
                  f'with {len(worker_proc_train_ids)} trains.')

            worker_sel_proc = sel_proc.select_trains(extra_data.by_id[worker_proc_train_ids])

            t_loop0 = time.perf_counter()

            for i_train, (train_id, train_data_proc) in enumerate(worker_sel_proc.trains()):

                # index of this train on the raw run axis (local to this rank)
                i_raw = np.searchsorted(worker_raw_train_ids, train_id)

                stack = extra_data.stack_detector_data(train_data_proc, 'image.data') # pulses, modules, fast scan, slow scan

                worker_sum_im += np.sum( stack, axis=0, dtype=np.float64)
                worker_sumsq_im += np.sum(np.square(stack, dtype=np.float64), axis=0)
                worker_train_in_proc[i_raw] = True

                if mpi_rank == 0 and i_train % 10 == 0:
                    t_loop1 = time.perf_counter() - t_loop0
                    print(f'Loop {i_train} took {round(t_loop1)} seconds.')
                    t_loop0 = time.perf_counter()

        except Exception:
            import traceback
            traceback.print_exc()
            mpi_comm.Abort(1)

    else:
        print(f'Worker {mpi_rank}: no proc trains assigned, contributing zeros.')

    if mpi_rank == 0:
        print('Starting reduction.')

    # Sum and sum-of-squares reductions (float64 buffers, inferred MPI type)
    run_sum_im = np.zeros(cnst.DET_SHAPE) if mpi_rank == 0 else None
    run_sumsq_im = np.zeros(cnst.DET_SHAPE) if mpi_rank == 0 else None

    mpi_comm.Reduce(worker_sum_im, run_sum_im, op=MPI.SUM, root=0)
    mpi_comm.Reduce(worker_sumsq_im, run_sumsq_im, op=MPI.SUM, root=0)

    # Per-train flags on the raw run axis, gathered in rank order (matches raw_train_ids)
    run_train_in_proc_gathered = mpi_comm.gather(worker_train_in_proc, root=0)

    if mpi_rank == 0:
        # Mean over all pulses in the run, per pixel
        print('Reduction finished. Calculating statistics from run.')

        run_train_in_proc = np.concatenate(run_train_in_proc_gathered, axis=0)
        n_trains = int(run_train_in_proc.sum())   # trains actually summed (divisor)

        if n_trains == 0:
            raise RuntimeError(f'Run {args.run}: no trains with proc detector data in the first {n_trains_raw} raw trains.')

        run_mean_im = run_sum_im / (n_pulses_per_train*n_trains)

        # Population variance (ddof=0), clamped to avoid tiny negative values from roundoff
        run_vari_im = np.maximum(run_sumsq_im / (n_pulses_per_train*n_trains) - run_mean_im ** 2, 0)


        t1 = time.perf_counter() - t0
        print(f'Total calculation time: {round(t1/60, 2)} minutes')

        with paths.open_h5('pixel_stats', args.run, mode='w') as h5out:
            h5out['/calc_time_min'] = round(t1/60, 2)

            h5out['/mean_im'] = run_mean_im
            h5out['/sum_im'] = run_sum_im
            h5out['/sumsq_im'] = run_sumsq_im
            h5out['/vari_im'] = run_vari_im

            h5out['/raw_train_ids'] = raw_train_ids         # full run axis, same as calc_pulse_stats.py
            h5out['/trains_in_proc'] = run_train_in_proc     # False where proc has no detector data
            h5out['/n_pulses_per_train'] = n_pulses_per_train
            h5out['/n_trains_raw'] = n_trains_raw
            h5out['/n_trains_proc'] = n_trains_proc
            h5out['/run'] = args.run
