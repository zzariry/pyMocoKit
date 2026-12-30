from __future__ import annotations
import os
import shutil
from time import sleep
from typing import Optional
import logging
import numpy as np
from concurrent.futures import ThreadPoolExecutor, Future, wait
from queue import Queue
from threading import Thread

from .data_io import load_dat_basics
from .motion import prepare_tcl_data
from .utils import plot_concat_curves
from .gridding import correct_kspace_and_save
from .ipat import parallel_imaging
from .residual import prepare_residual_data

## parts of the geometry of the Tcl modes, all applied by default
FIXES           = ('axes', 'order', 'borders', 'phase', 'center')

def select_fixes(fix) -> tuple:
    """ None or 'all' : everything, 'none' : behaviour of version 0.1.0, or a list of names of FIXES """
    names = ('all',) if fix is None else (fix,) if isinstance(fix, str) else tuple(fix)
    if set(names) - {*FIXES, 'all', 'none'} or ('none' in names and len(names) > 1):
        raise ValueError(f"fix must be 'all', 'none' or a list of {', '.join(FIXES)} !")
    return FIXES if 'all' in names else () if 'none' in names else names

def Recon(working_path  : str,
        Tcl             : bool = False,
        Tcl_dir         : Optional[str] = None,
        reverse_moco    : bool = False,
        smooth_Tcl      : bool = False,
        NavMOCO         : bool = False,
        Nav_file        : Optional[str] = None,
        noMOCO          : bool = True,
        no_reacq        : bool = False,
        mv2center       : bool = False,
        use_pocs        : bool = True,
        nthreads        : int = 10,
        device          : str = "cuda:0",
        residual        : Optional[str] = None,
        clock           : Optional[str] = None,
        delay           : float = 0.,
        lowpass         : Optional[float] = None,
        traj_file       : Optional[str] = None,
        traj_match      : str = "line",
        tag             : str = "",
        fix             : Optional[tuple] = None,) -> None:
    """
    Main function to call for the reconstruction
    working_path    : path to the folder containing the .dat file
    Tcl             : whether to use Tcl motion correction or not
    Tcl_dir         : path to the folder containing the Tcl files
    reverse_moco    : whether to reverse the motion correction or not (only for Tcl prospective corrected data)
    smooth_Tcl      : whether to smooth the Tcl motion curves or not
    NavMOCO         : whether to use NavMOCO or not (not implemented yet)
    Nav_file        : path to the navigator file (not implemented yet)
    noMOCO          : whether to reconstruct the original data or not
    no_reacq        : whether to reconstruct the original data without reacquisition (can only be used with noMOCO and reverse_moco)
    mv2center       : whether to move the motion to the center of kspace or not
    device          : device to use for the reconstruction (default: 'cuda:0')
    _debug_         : whether to use debug mode or not (more logging)
    residual        : None, 'noreacq', 'reacq' or 'both' - correct the motion left by the prospective correction, on the kspace
                      without and / or with the reacquired TRs (see recon_residual)
    clock           : 'local' or 'camera' - default is 'local' for the Tcl modes, 'camera' for the residual mode
    delay           : ms added to the time at which the head pose is read
    lowpass         : cut-off (Hz) of the low pass applied on the tracked poses, residual mode only (default: none)
    traj_file       : residual mode with the motion read from this file instead of the Tcl files
    traj_match      : 'line' or 'train' - how the rows of traj_file are given to the readouts
    tag             : added to the output names of the residual mode
    fix             : geometry of the Tcl modes: None or 'all' (default), 'none' (version 0.1.0), or a list of 'axes', 'order', 'borders',
                      'phase', 'center'
    """

    if residual or traj_file:
        residual = residual or 'noreacq'
        if residual not in ('noreacq', 'reacq', 'both'):
            raise ValueError("residual must be 'noreacq', 'reacq' or 'both' !")
        if reverse_moco or mv2center or smooth_Tcl or NavMOCO or fix:
            raise ValueError("The residual mode cannot be used with -reverse, -center, -smooth, -nav or -fix !")
        if not traj_file and not (Tcl and Tcl_dir):
            raise ValueError("The residual mode needs -tcl and -td (or a trajectory file) !")

        recon_residual(working_path, Tcl_dir, residual, clock or 'camera', delay, lowpass, traj_file, traj_match, tag,
                       noMOCO, no_reacq, use_pocs, nthreads, device)
        return

    fix = select_fixes(fix)

    if lowpass or tag:
        raise ValueError("lowpass and tag can only be used with the residual mode !")

    if no_reacq:
        assert Tcl, "no_reacq can only be used with noMOCO and reverse_moco set to True ! "

        ## assume noMOCO and reverse_moco are True if no_reacq is True
        noMOCO       = True
        reverse_moco = True

    ## Load data
    dat_basics      = load_dat_basics(working_path, reverse_moco=reverse_moco, noMOCO=noMOCO)
    
    logging.info("Data loaded with shape: {} ! ".format(dat_basics.data_set.shape))
    
    ## Init moco_sys dict
    dat_basics.moco_sys = {}

    ## load tcl data
    if Tcl      :
        prepare_tcl_data(working_path, Tcl_dir, dat_basics, reverse_moco=reverse_moco, mv2center=mv2center, smooth_Tcl=smooth_Tcl,
                         clock=clock or 'local', delay=delay, fix=fix)
        logging.info("Tcl MOCO matrices prepared and saved ! ")

    if NavMOCO  :
        raise NotImplementedError("NavMOCO implementation must be adapted to the new pipeline ! ")
    
    if noMOCO   :
        # create identity matrices for noMoco
        dat_basics.moco_sys['noMoco'] = np.tile(np.eye(4, dtype=np.float32),
                                        (dat_basics.rHrps[1]*dat_basics.rHrps[2]*dat_basics.nAve, 1, 1)
                                       ).reshape(dat_basics.rHrps[1], dat_basics.rHrps[2], dat_basics.nAve, 4, 4)

        logging.info("NoMoco - Identity array of shape {} created ! ".format(dat_basics.moco_sys['noMoco'].shape))

    ##############
    ## For comparison plot motion curves
    if (len(dat_basics.moco_sys) == 2 and 'noMoco' not in dat_basics.moco_sys.keys()) or len(dat_basics.moco_sys) > 2:
        plot_concat_curves(dat_basics, working_path)


    ## TODO: Create function for reconstruction (PF handling / iFFT) without passing trough non-Cartisian gridding
    ## even with identity matrices

    ## Begin iPAT reconstruction
    if nthreads > 1:
        use_multithreading = True
    else:
        use_multithreading = False
    
    to_grappa  = Queue()
    after_ipat = Queue()

    if dat_basics.have_reacq:
        if max(dat_basics.Arps) != 1:

            # first submit moco grappa if needed
            if not dat_basics.ksp_exist["base"]:
                margs = {"dat_basics": dat_basics, "working_path": working_path,
                        "is_nomoco": False, "use_multithreading": use_multithreading,
                        "max_workers": nthreads}

                to_grappa.put(margs)
            
            # second submit noMoco grappa if needed
            if noMOCO and reverse_moco and not dat_basics.ksp_exist["nomoco"]:
                margs = {"dat_basics": dat_basics, "working_path": working_path,
                        "is_nomoco": True, "use_multithreading": use_multithreading,
                        "max_workers": nthreads}
                to_grappa.put(margs)
            
            #  base kspace already exists --> send directly to MOCO regrid
            if dat_basics.ksp_exist["base"]:
                for var in dat_basics.moco_sys:
                    if var != 'noMoco':
                        margs = {"dat_basics": dat_basics, "var" : var, "working_path": working_path,
                                "is_nomoco": False, "use_pocs": use_pocs, "device": device}
                        after_ipat.put(margs)
            
                ## noMoco without reacquisition - only when reverse moco and tcl are on
                ## use base kspace as ipat was done with reacquisition lines
                if no_reacq:
                    margs = {"dat_basics": dat_basics, "var" : 'noMoco', "working_path": working_path,
                            "is_nomoco": True, "no_reacq": True, "use_pocs": use_pocs, "device": device}
                    after_ipat.put(margs)

            if dat_basics.ksp_exist["nomoco"]:
                #  nomoco kspace already exists --> send directly to MOCO regrid
                margs = {"dat_basics": dat_basics, "var" : 'noMoco', "working_path": working_path,
                        "is_nomoco": True, "use_pocs": use_pocs, "device": device}
                after_ipat.put(margs)

        else:
            #  no iPAT --> send directly to MOCO regrid
            for var in dat_basics.moco_sys:
                if var != 'noMoco':
                    margs = {"dat_basics": dat_basics, "var" : var, "working_path": working_path,
                            "is_nomoco": False, "use_pocs": use_pocs, "device": device}
                    after_ipat.put(margs)

            ## noMoco without reacquisition - only when reverse moco and tcl are on
            if no_reacq:
                margs = {"dat_basics": dat_basics, "var" : 'noMoco', "working_path": working_path,
                        "is_nomoco": True, "no_reacq": True, "use_pocs": use_pocs, "device": device}
                after_ipat.put(margs)

            if noMOCO and reverse_moco:
                margs = {"dat_basics": dat_basics, "var": 'noMoco', "working_path": working_path,
                        "is_nomoco": True, "use_pocs": use_pocs, "device": device}
                after_ipat.put(margs)
    else:
        # no reacquisition lines present in the data
        # run grappa if needed on base and use for all reconstructions
        if max(dat_basics.Arps) != 1:

            # first submit moco grappa if needed
            if not dat_basics.ksp_exist["base"]:
                margs = {"dat_basics": dat_basics, "working_path": working_path,
                        "is_nomoco": False, "use_multithreading": use_multithreading,
                        "max_workers": nthreads}

                to_grappa.put(margs)
            
            #  base kspace already exists --> send directly to MOCO regrid
            if dat_basics.ksp_exist["base"]:
                for var in dat_basics.moco_sys:
                    if var != 'noMoco':
                        margs = {"dat_basics": dat_basics, "var" : var, "working_path": working_path,
                                "is_nomoco": False, "use_pocs": use_pocs, "device": device}
                        after_ipat.put(margs)

                ## nomoco kspace is the same as base kspace as no reacq lines
                if noMOCO:
                    ## 
                    margs = {"dat_basics": dat_basics, "var": 'noMoco', "working_path": working_path,
                            "is_nomoco": True, "no_reacq": no_reacq, "use_pocs": use_pocs, "device": device}
                    after_ipat.put(margs)
        
        else:
            #  no iPAT --> send directly to MOCO regrid
            for var in dat_basics.moco_sys:
                if var != 'noMoco':
                    margs = {"dat_basics": dat_basics, "var" : var, "working_path": working_path,
                            "is_nomoco": False, "use_pocs": use_pocs, "device": device}
                    after_ipat.put(margs)
            
            if noMOCO:
                ## 
                margs = {"dat_basics": dat_basics, "var": 'noMoco', "working_path": working_path,
                        "is_nomoco": True, "no_reacq": no_reacq, "use_pocs": use_pocs, "device": device}
                after_ipat.put(margs)
            

    def grappa_worker():
        while True:
            try:
                args = to_grappa.get(timeout=1)
            except:
                break

            res     = parallel_imaging(**args)

            if dat_basics.have_reacq:
                if res == "moco":
                    for var in dat_basics.moco_sys:
                        if var != 'noMoco':         
                            margs = {"dat_basics": dat_basics, "var": var, "working_path": working_path,
                                    "is_nomoco": False, "use_pocs": use_pocs, "device": device}
                            after_ipat.put(margs)
                        
                    if no_reacq:
                        ## noMoco without reacquisition - only when reverse moco and tcl are on
                        margs = {"dat_basics": dat_basics, "var": 'noMoco', "working_path": working_path,
                                "is_nomoco": True, "no_reacq": True, "use_pocs": use_pocs, "device": device}
                        after_ipat.put(margs)

                else: ## nomoco
                    margs = {"dat_basics": dat_basics, "var": 'noMoco', "working_path": working_path,
                            "is_nomoco": True, "use_pocs": use_pocs, "device": device}
                    after_ipat.put(margs)
            
            else:
                # dat_basics.nomoco_ksp = dat_basics.data_set

                ## res will always be "moco" as no reacq lines
                for var in dat_basics.moco_sys:
                    if var != 'noMoco':
                        margs = {"dat_basics": dat_basics, "var": var, "working_path": working_path,
                                "is_nomoco": False, "use_pocs": use_pocs, "device": device}
                        after_ipat.put(margs)

                if noMOCO:
                    ## noMoco without reacquisition - only when reverse moco and tcl are on
                    margs = {"dat_basics": dat_basics, "var": 'noMoco', "working_path": working_path,
                            "is_nomoco": True, "no_reacq": no_reacq, "use_pocs": use_pocs, "device": device}
                    after_ipat.put(margs)

            to_grappa.task_done()
    

    if not to_grappa.empty():
        logging.info("Starting GRAPPA reconstruction ")
        threads     = []
        n_workers   = min(to_grappa.qsize(), 1)

        for _ in range(n_workers):
            t = Thread(target=grappa_worker)
            t.start()
            threads.append(t)
        
        # Wait for all tasks to be done
        to_grappa.join()

        # Stop workers
        for t in threads:
            t.join()
        
        logging.info("GRAPPA reconstruction done ! ")
    
    ## After ipat - regrid with MOCO
    logging.info("Starting final kspace correction and saving ")
    while not after_ipat.empty() or \
        not to_grappa.empty() or \
            (any(t.is_alive() for t in threads) if 'threads' in locals() else False):
        try:
            args = after_ipat.get(timeout=1)
        except:
            sleep(15)
            continue

        correct_kspace_and_save(**args, fix=fix)

        after_ipat.task_done()

    logging.info("All tasks done ! ")


def recon_residual(working_path : str,
                   Tcl_dir      : Optional[str],
                   residual     : str,
                   clock        : str,
                   delay        : float,
                   lowpass      : Optional[float],
                   traj_file    : Optional[str],
                   traj_match   : str,
                   tag          : str,
                   noMOCO       : bool,
                   no_reacq     : bool,
                   use_pocs     : bool,
                   nthreads     : int,
                   device       : str) -> None:
    """
    Correct the motion left by the prospective correction (hybrid correction)

    Two kspaces can be used, the same ones as for the images without retrospective correction:
        noreacq : originals only                                    --> Reco_Residual_noreacq.nii   (Reco_noMoco_noreacq.nii)
        reacq   : last reacquired copy in place of the originals    --> Reco_Residual_reacq.nii     (Reco_noMoco.nii)
    noMOCO and no_reacq add the images between brackets, from the same kspaces.
    With a trajectory file, the names begin with Reco_Traj.
    """

    versions    = ('noreacq', 'reacq') if residual == 'both' else (residual,)
    need_reacq  = 'reacq' in versions or noMOCO

    dat_basics  = load_dat_basics(working_path, reverse_moco=need_reacq, noMOCO=need_reacq)
    logging.info("Data loaded with shape: {} ! ".format(dat_basics.data_set.shape))

    if not dat_basics.have_reacq:
        logging.info("No reacquisition lines in the data: the images with and without reacquisition are the same.")

    ## Matrices first: errors in the motion files stop here, before GRAPPA
    dat_basics.moco_sys = {}
    var_names   = prepare_residual_data(working_path, Tcl_dir, dat_basics, versions, clock, delay, lowpass,
                                        traj_file, traj_match, tag)

    if noMOCO or no_reacq:
        dat_basics.moco_sys['noMoco'] = np.tile(np.eye(4, dtype=np.float32), (*dat_basics.rHrps[1:], dat_basics.nAve, 1, 1))

    ## GRAPPA on the kspaces needed only
    if max(dat_basics.Arps) != 1:
        margs   = {"dat_basics": dat_basics, "working_path": working_path,
                   "use_multithreading": nthreads > 1, "max_workers": nthreads}

        if not dat_basics.ksp_exist["base"] and ('noreacq' in versions or no_reacq or not dat_basics.have_reacq):
            parallel_imaging(is_nomoco=False, **margs)
        if dat_basics.have_reacq and need_reacq and not dat_basics.ksp_exist["nomoco"]:
            parallel_imaging(is_nomoco=True, **margs)

    if not dat_basics.have_reacq:
        dat_basics.nomoco_ksp = dat_basics.data_set

    cargs   = {"dat_basics": dat_basics, "working_path": working_path, "use_pocs": use_pocs, "device": device}

    if no_reacq:
        correct_kspace_and_save(var='noMoco', is_nomoco=True, no_reacq=True, **cargs)
    if noMOCO and not (no_reacq and not dat_basics.have_reacq):     ## already saved with no_reacq in that case
        correct_kspace_and_save(var='noMoco', is_nomoco=True, **cargs)

    for i, (var, version) in enumerate(zip(var_names, versions)):
        if i > 0 and not dat_basics.have_reacq:
            shutil.copyfile(os.path.join(working_path, f"Reco_{var_names[0]}.nii"), os.path.join(working_path, f"Reco_{var}.nii"))
            continue
        correct_kspace_and_save(var=var, is_nomoco=(version == 'reacq'), fix=('phase', 'center'), **cargs)

    logging.info("All tasks done ! ")
