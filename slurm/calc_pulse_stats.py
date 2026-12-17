import h5py
import numpy as np
import cnst
import argparse
import extra_data
import extra_geom
import time
import os
from pyFAI.integrator.azimuthal import AzimuthalIntegrator
from mpi4py import MPI


if __name__ == '__main__':

    t0 = time.perf_counter()

    mpi_comm = MPI.COMM_WORLD
    mpi_rank = mpi_comm.Get_rank()
    mpi_size = mpi_comm.Get_size()

    if mpi_rank == 0:
        print(f'Running MPI with {mpi_size} rank(s).')

    parser = argparse.ArgumentParser("Calculate powder patterns and pulse intensities for every pulse in the run")
    parser.add_argument("--test", action='store_true', help='Limit to the first 100 trains for testing')
    parser.add_argument("run", type=int, help='Run number.')
    args = parser.parse_args()

    # ---- geometry and mask ----------------------------------------------------
    geom = extra_geom.AGIPD_1MGeometry.from_crystfel_geom(cnst.GEOM_FILE)

    mask_file = f'{cnst.MASK_DIR}/r{args.run:04}_mask.h5'
    if not os.path.exists(mask_file):
        raise FileNotFoundError(f'Mask file not found: {mask_file}')

    with h5py.File(mask_file, 'r') as f:
        mask_panels = f['/panels_im'][()]
        mask_bars = f['/bars_im'][()]
        mask_old = f['/old_im'][()]

    bad_pixels = mask_panels | mask_bars | mask_old

    # ---- run metadata ----------------------------------------------------------
    run_raw = extra_data.open_run(proposal=cnst.PROPOSAL_NUM, run=args.run, data='raw')
    run_proc = extra_data.open_run(proposal=cnst.PROPOSAL_NUM, run=args.run, data='proc')

    #get dist and wavelength, xgm data, image data
    clen_m = (run_raw.get_run_value('SPB_IRU_AGIPD1M/MOTOR/Z_STEPPER', 'actualPosition') + cnst.DET_OFFSET_MM) / 1000.0
    wavelength_m = (12.3984 / (cnst.PHOTON_EV * 1e-3)) * 1e-10
    sel_raw = run_raw.select('SPB_XTD9_XGM/XGM/DOOCS', 'pulseEnergy.photonFlux.value', require_all=True)

    
    sel_proc = run_proc.select('SPB_DET_AGIPD1M-1/DET/*CH0:xtdf', 'image.data', require_all=True)

    if args.test:
        raw_train_ids = run_raw.train_ids[:100]
        proc_train_ids = run_proc.train_ids[:100]
    else:
        raw_train_ids = run_raw.train_ids
        proc_train_ids = run_proc.train_ids

        
    

    n_trains_raw = len(raw_train_ids)
    n_trains_proc = len(proc_train_ids)

    raw_train_timestamps = run_raw.train_timestamps()[:n_trains_raw]

    n_pulses_per_train = run_proc.detector_info('SPB_DET_AGIPD1M-1/CORR/0CH0:output')['frames_per_train']

    if mpi_rank == 0:
        print(f'Calculating pulse stats for run {args.run} with {n_trains_raw} raw trains ({n_trains_proc} proc trains), '
              f'{n_pulses_per_train} pulses per train, clen {clen_m:.4f} m, energy {cnst.PHOTON_EV} eV.')

    worker_raw_train_ids = np.array_split(raw_train_ids, mpi_size)[mpi_rank]
    worker_proc_train_ids = np.intersect1d(worker_raw_train_ids, proc_train_ids)

    n_worker_trains_raw = len(worker_raw_train_ids)
    n_worker_trains_proc = len(worker_proc_train_ids)

    # ---- pyFAI integrator and q range from the detector edges -----------------
    ai = AzimuthalIntegrator(
            detector=geom.to_pyfai_detector(),
            dist=clen_m,
            wavelength=wavelength_m,
            )

    shape_2d = (16 * 512, 128)
    bad_2d = bad_pixels.reshape(shape_2d)
    q_all = ai.array_from_unit(shape=shape_2d, typ='center', unit='q_nm^-1')
    qmin = float(q_all[~bad_2d].min())
    qmax = float(q_all[~bad_2d].max())

    # ---- per-rank accumulators, defined on every rank so the collectives always work
    worker_pulse_inten = np.full((n_worker_trains_raw, n_pulses_per_train), np.nan)
    worker_xgm = np.full(n_worker_trains_raw, np.nan)          # one XGM value per train
    worker_powders = np.full((n_worker_trains_raw, n_pulses_per_train, 256), np.nan, dtype=np.float32)
    worker_train_in_proc = np.zeros(n_worker_trains_raw, dtype=bool)
    #worker_cell_id = np.full((n_worker_trains_raw, n_pulses_per_train), -1, dtype=np.int64)    # -1 where no proc data
    #worker_pulse_id = np.full((n_worker_trains_raw, n_pulses_per_train), -1, dtype=np.int64)
    worker_qint = None


    if n_worker_trains_raw > 0:

        try:
            if n_worker_trains_proc>0:
                print(f'Worker {mpi_rank}: First/Last train id is {worker_proc_train_ids[0]}, {worker_proc_train_ids[-1]}, '
                      f'with {n_worker_trains_proc} trains.')

                t_loop0 = time.perf_counter()
                worker_sel_proc = sel_proc.select_trains(extra_data.by_id[worker_proc_train_ids])
                for train_id, train_data_proc in worker_sel_proc.trains():

                    i_train = np.searchsorted(worker_raw_train_ids, train_id)

                    stack = extra_data.stack_detector_data(train_data_proc, 'image.data')  # pulses, modules, fast scan, slow scan
                    worker_train_in_proc[i_train] = True

                    # cell and pulse IDs are per pulse, the same for every module: read module 0
                    #module_src = next(iter(train_data_proc))
                    #cell = np.asarray(train_data_proc[module_src]['image.cellId']).ravel()
                    #pulse_ids = np.asarray(train_data_proc[module_src]['image.pulseId']).ravel()
                    #if cell.size != n_pulses_per_train or pulse_ids.size != n_pulses_per_train:
                    #    raise ValueError(f'Train {train_id}: {cell.size} cell IDs and {pulse_ids.size} pulse IDs, '
                    #                     f'expected {n_pulses_per_train}.')
                    #worker_cell_id[i_train, :] = cell
                    #worker_pulse_id[i_train, :] = pulse_ids

                    pulse_inten = np.nanmean(np.where(bad_pixels, np.nan, stack), axis=(1, 2, 3))
                    worker_pulse_inten[i_train, :] = pulse_inten

                    for i_pulse, pulse in enumerate(stack):
                        res = ai.integrate1d(
                                pulse.reshape(shape_2d),
                                npt=256,
                                polarization_factor=None,
                                unit='q_nm^-1',
                                radial_range=(qmin, qmax),
                                mask=bad_2d,
                                )
                        if worker_qint is None:
                            worker_qint = res.radial
                        worker_powders[ i_train, i_pulse] = res.intensity

                    if mpi_rank == 0 and i_train % 10 == 0:
                        t_loop1 = time.perf_counter() - t_loop0
                        print(f'Loop {i_train} took {round(t_loop1)} seconds.')
                        t_loop0 = time.perf_counter()

            # XGM is one value per train: store it at the row matching this train's ID
            worker_sel_raw = sel_raw.select_trains(extra_data.by_id[worker_raw_train_ids])
            for train_id, train_data_raw in worker_sel_raw.trains():
                idx = np.searchsorted(worker_raw_train_ids, train_id)
                xgm_val = train_data_raw['SPB_XTD9_XGM/XGM/DOOCS']['pulseEnergy.photonFlux.value']
                worker_xgm[idx] = np.asarray(xgm_val).item()

        except Exception:
            import traceback
            traceback.print_exc()
            mpi_comm.Abort(1)

    else:
        print(f'Worker {mpi_rank}: no trains assigned, contributing nothing.')

   # ---- each rank writes its own powder block -------------------------------
    rank_path = f'{cnst.PULSE_STATS_DIR}/r{args.run:04}_pulse_stats_rank{mpi_rank:03}.h5'
    with h5py.File(rank_path, 'w') as h5rank:
        h5rank['/powders'] = worker_powders
        h5rank['/train_ids'] = worker_raw_train_ids

    # ---- small arrays still go to rank 0 ---------------------------------------
    run_pulse_inten_gathered = mpi_comm.gather(worker_pulse_inten, root=0)
    run_xgm_gathered = mpi_comm.gather(worker_xgm, root=0)
    run_train_in_proc_gathered = mpi_comm.gather(worker_train_in_proc, root=0)
    qint_gathered = mpi_comm.gather(worker_qint, root=0)
    #run_cell_id_gathered = mpi_comm.gather(worker_cell_id, root=0)
    #run_pulse_id_gathered = mpi_comm.gather(worker_pulse_id, root=0)

    mpi_comm.Barrier()          # make sure every rank file is closed before rank 0 finishes

    if mpi_rank == 0:

        print('Gather finished. Writing metadata file.')

        run_pulse_inten = np.concatenate(run_pulse_inten_gathered, axis=0)
        run_xgm = np.concatenate(run_xgm_gathered, axis=0)           # shape (n_trains,)
        run_train_in_proc = np.concatenate(run_train_in_proc_gathered, axis=0)
        qint = next(q for q in qint_gathered if q is not None)
        #run_cell_id = np.concatenate(run_cell_id_gathered, axis=0)     # (n_trains_raw, n_pulses_per_train)
        #run_pulse_id = np.concatenate(run_pulse_id_gathered, axis=0)

        t1 = time.perf_counter() - t0
        print(f'Total calculation time: {round(t1/60, 2)} minutes')

        with h5py.File(f'{cnst.PULSE_STATS_DIR}/r{args.run:04}_pulse_stats.h5', 'w') as h5out:

            h5out['/calc_time_min'] = round(t1/60, 2)

            h5out['/mask'] = bad_pixels
            h5out['/qint'] = qint
            h5out['/nq'] = 256
            h5out['/qmin'] = qmin
            h5out['/qmax'] = qmax
            h5out['/clen_m'] = clen_m
            h5out['/photon_ev'] = cnst.PHOTON_EV

            h5out['/pulse_inten'] = run_pulse_inten     # (n_trains, n_pulses_per_train), NaN if no detector data
            h5out['/xgm'] = run_xgm                     # (n_trains,)

            #h5out['/cell_id'] = run_cell_id                 # (n_trains_raw, n_pulses_per_train), -1 where no proc data
            #h5out['/pulse_id'] = run_pulse_id               # same shape as cell_id
            h5out['/raw_train_timestamps'] = raw_train_timestamps.astype('datetime64[ns]').astype(np.int64)  # ns since epoch

            h5out['/raw_train_ids'] = raw_train_ids         # full run axis
            h5out['/trains_in_proc'] = run_train_in_proc       # False where proc has no detector data
            h5out['/n_pulses_per_train'] = n_pulses_per_train
            h5out['/n_trains_raw'] = n_trains_raw
            h5out['/n_trains_proc'] = n_trains_proc
            h5out['/run'] = args.run