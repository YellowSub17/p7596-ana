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

    if mpi_rank == 0:
        print('calc_run_mean.py')
        print(f'Running MPI with {mpi_size} rank(s).')

    parser = argparse.ArgumentParser("Calculate mean of run.")
    parser.add_argument("run", type=int, help='Run number.')
    args = parser.parse_args()

    with h5py.File(f'{cnst.MASK_FILE}', 'r') as f:
        global_mask = f['/mask'][:]
    

    run_proc = extra_data.open_run(proposal=cnst.PROPOSAL_NUM, run=args.run, data='proc')
    sel_proc = run_proc.select('SPB_DET_AGIPD1M-1/DET/*CH0:xtdf', 'image.data', require_all=True)

    run_raw = extra_data.open_run(proposal=cnst.PROPOSAL_NUM, run=args.run, data='raw')
    sel_raw = run_raw.select('SPB_XTD9_XGM/XGM/DOOCS', require_all=True)

    run_train_ids = sel_proc.train_ids[:100]  # TEMPORARY: first 100 trains only
    n_trains = len(run_train_ids)

    n_pulses_per_train = run_proc.detector_info('SPB_DET_AGIPD1M-1/CORR/0CH0:output')['frames_per_train']

    if mpi_rank == 0:
        print(f'Calculating average for run {args.run} with {n_trains} trains, {n_pulses_per_train} pulses per train.')

    worker_train_ids = np.array_split(run_train_ids, mpi_size)[mpi_rank]

    # Per-rank accumulators, defined on every rank so the collective calls below always work.
    worker_pulse_inten = np.zeros((worker_train_ids.size, n_pulses_per_train))
    worker_xgm = np.zeros(worker_train_ids.size)
    worker_proc_ids = np.zeros(worker_train_ids.size, dtype=np.uint64)
    worker_sum_im = np.zeros(cnst.DET_SHAPE)
    worker_sumsq_im = np.zeros(cnst.DET_SHAPE)

    # Welford state: frame count, running mean, running sum of squared deviations
    w_n = 0
    w_mean = np.zeros(cnst.DET_SHAPE)
    w_M2 = np.zeros(cnst.DET_SHAPE)

    if worker_train_ids.size > 0:
        print(f'Worker {mpi_rank}: First/Last train id is {worker_train_ids[0]}, {worker_train_ids[-1]}, with {len(worker_train_ids)} trains.')

        worker_sel_proc = sel_proc.select_trains(extra_data.by_id[worker_train_ids])
        worker_sel_raw = sel_raw.select_trains(extra_data.by_id[worker_train_ids])

        t_loop0 = time.perf_counter()

        for i_train, (train_id, train_data_proc) in enumerate(worker_sel_proc.trains()):
            worker_proc_ids[i_train] = train_id

            stack = extra_data.stack_detector_data(train_data_proc, 'image.data')  # pulses, modules, fast scan, slow scan

            # Welford / Chan batch update: each pulse is one frame
            k = stack.shape[0]
            b_mean = stack.mean(axis=0)
            b_M2 = ((stack - b_mean) ** 2).sum(axis=0)

            delta = b_mean - w_mean
            new_n = w_n + k
            w_mean += delta * (k / new_n)
            w_M2 += b_M2 + delta ** 2 * (w_n * k / new_n)
            w_n = new_n

            pulse_inten = np.mean(stack, axis=(1, 2, 3))
            worker_pulse_inten[i_train, :] = pulse_inten

            worker_sum_im += np.sum(stack, axis=0)
            worker_sumsq_im += np.sum(stack ** 2, axis=0)

            if mpi_rank == 0 and i_train % 10 == 0:
                t_loop1 = time.perf_counter() - t_loop0
                print(f'Loop {i_train} took {round(t_loop1)} seconds.')
                t_loop0 = time.perf_counter()

        for i_train, (train_id, train_data_raw) in enumerate(worker_sel_raw.trains()):
            if train_id != worker_proc_ids[i_train]:
                raise RuntimeError(f'Worker {mpi_rank}: train mismatch at index {i_train}: '
                                   f'proc {worker_proc_ids[i_train]} vs raw {train_id}')
            xgm_val = train_data_raw['SPB_XTD9_XGM/XGM/DOOCS']['pulseEnergy.photonFlux.value']
            worker_xgm[i_train] = xgm_val
    else:
        print(f'Worker {mpi_rank}: no trains assigned, contributing zeros.')

    # Sum and sum-of-squares reductions (float64 buffers, inferred MPI type)
    run_sum_im = np.zeros(cnst.DET_SHAPE) if mpi_rank == 0 else None
    run_sumsq_im = np.zeros(cnst.DET_SHAPE) if mpi_rank == 0 else None

    mpi_comm.Reduce(worker_sum_im, run_sum_im, op=MPI.SUM, root=0)
    mpi_comm.Reduce(worker_sumsq_im, run_sumsq_im, op=MPI.SUM, root=0)

    run_pulse_inten_gathered = mpi_comm.gather(worker_pulse_inten, root=0)
    run_xgm_gathered = mpi_comm.gather(worker_xgm, root=0)
    gathered_welford = mpi_comm.gather((w_n, w_mean, w_M2), root=0)

    if mpi_rank == 0:

        # Merge per-rank Welford statistics
        N = 0
        run_mean_im = None
        run_M2_im = None
        for n_b, mean_b, M2_b in gathered_welford:
            if n_b == 0:
                continue
            if N == 0:
                N, run_mean_im, run_M2_im = n_b, mean_b.copy(), M2_b.copy()
                continue
            delta = mean_b - run_mean_im
            new_N = N + n_b
            run_mean_im += delta * (n_b / new_N)
            run_M2_im += M2_b + delta ** 2 * (N * n_b / new_N)
            N = new_N
        run_vari_im = run_M2_im / N

        # Cross-check against the sum-based mean and variance
        run_mean_sum = run_sum_im / N
        run_vari_sum = run_sumsq_im / N - run_mean_sum ** 2
        print(f'Check: max |mean_welford - mean_sum| = {np.max(np.abs(run_mean_im - run_mean_sum)):.3e}')
        print(f'Check: max |vari_welford - vari_sum| = {np.max(np.abs(run_vari_im - run_vari_sum)):.3e}')

        # Mask from mean and variance images
        eps = 1e-12
        dead = ~np.isfinite(run_mean_im) | (run_mean_im <= 0)

        # per module, compare each pixel to the module's typical value
        # (assumes DET_SHAPE is (modules, y, x))
        med = np.nanmedian(run_mean_im, axis=(1, 2), keepdims=True)
        mad = np.nanmedian(np.abs(run_mean_im - med), axis=(1, 2), keepdims=True) + eps
        hot = np.abs(run_mean_im - med) > 6 * 1.4826 * mad

        # noisy pixels: coefficient of variation far above typical
        cv = np.sqrt(run_vari_im) / (run_mean_im + eps)
        cv_med = np.nanmedian(cv, axis=(1, 2), keepdims=True)
        cv_mad = np.nanmedian(np.abs(cv - cv_med), axis=(1, 2), keepdims=True) + eps
        noisy = np.abs(cv - cv_med) > 6 * 1.4826 * cv_mad

        run_mask = ~(dead | hot | noisy)  # True = good pixel

        mask = (global_mask == 1) & run_mask
        

        run_pulse_inten = np.concatenate(run_pulse_inten_gathered, axis=0)
        run_xgm = np.concatenate(run_xgm_gathered, axis=0)

        t1 = time.perf_counter() - t0
        print(f'Total calculation time: {round(t1/60, 2)} minutes')

        with h5py.File(f'{cnst.H5OUT_DIR}/r{args.run:04}_mean.h5', 'w') as h5out:
            h5out['/calc_time_min'] = round(t1/60, 2)

            h5out['/mean_im'] = run_mean_im
            h5out['/sum_im'] = run_sum_im
            h5out['/sumsq_im'] = run_sumsq_im
            h5out['/vari_im'] = run_vari_im
            h5out['/mask_im'] = mask

            h5out['/train_ids'] = run_train_ids
            h5out['/xgm'] = run_xgm
            h5out['/pulse_mean_adu'] = run_pulse_inten

            h5out['/n_pulses_per_train'] = n_pulses_per_train
            h5out['/n_trains'] = n_trains
            h5out['/run'] = args.run
