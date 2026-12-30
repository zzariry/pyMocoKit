import argparse
from .recon import Recon
from .logconfig import setup_logging
from .runtime import configure_runtime


DESCRIPTION = """
    Version Dec 01st, 2025 - by Z.Z :
    Pipeline to reconstruct MRI image with motion correction (TCL + GRAPPA + NUFFT)\n\n.
        Usage: 
    mocokit i /path/to/folder/dat 
    -tcl -td /path/to/tcl_dir -reverse -smooth 
    -orig 
    -center
    -no_pocs
    -device cuda:0 
    --cuda-visible-devices 0 
    --headless 
    --numpy-precision 6 
    """

def buildArgsParser():

    p = argparse.ArgumentParser(description=DESCRIPTION, 
                                formatter_class=argparse.RawTextHelpFormatter)

    p.add_argument("-i", dest="working_path", required=True,
                    help='Path of the input diffusion volume.')
    p.add_argument("-tcl", dest="Tcl", action="store_true",
                    help='Moco using TCL - must specify TCL dir using -td')
    p.add_argument("-td", dest="Tcl_dir",
                    help='Path to the TCL dir for motions')
    p.add_argument("-reverse", dest="reverse_moco", action="store_true",
                    help='Reverse phase-encode')
    p.add_argument("-smooth", dest="smoothTcl", action="store_true",
                    help='Smooth Tcl motion')
    p.add_argument("-nav", dest="NavMOCO", action="store_true",
                    help='Moco using nav - must specify .mat matrix file path using -nd')
    p.add_argument("-nd", dest="Nav_file",
                    help='Path to the nav (.mat) path for motions')
    p.add_argument("-orig", dest="noMOCO", action="store_true",
                    help='Output original image')
    p.add_argument("-orig_noreacq", dest="no_reacq", action="store_true",
                    help='Output noMOCO image without reacquisition - can only be used with -orig and -reverse')
    p.add_argument("-center", dest="mv2center", action="store_true",
                    help='Transform all motion estimates to kspace center sampling - tcl or nav moco must be on')
    p.add_argument("-residual", dest="residual", nargs="?", const="noreacq", choices=["noreacq", "reacq", "both"],
                    help='Correct the motion left by the prospective correction (hybrid correction):\n'
                         'tracked pose at each readout relative to the pose applied by the scanner for its TR.\n'
                         'Needs -tcl, -td and the *_motion.log file (in the .dat folder or in the TCL dir)\n'
                         '  noreacq : originals only, without the reacquired TRs (default if no value is given)\n'
                         '  reacq   : reacquired copies in place of the originals, each with its own time and applied pose\n'
                         '  both    : one image for each\n'
                         '-orig_noreacq and -orig add the images without residual correction, from the same kspaces')
    p.add_argument("-clock", dest="clock", choices=["local", "camera"], default=None,
                    help='Clock of the TCL frames: local (tracker PC, nearest frame) or camera (no jitter)\n'
                         'default is local for -tcl and -reverse, camera for -residual')
    p.add_argument("-delay", dest="delay", type=float, default=0.,
                    help='Delay in ms added to the time at which the head pose is read - default is 0')
    p.add_argument("-lowpass", dest="lowpass", type=float, default=None,
                    help='Cut-off (Hz) of a low pass on the tracked poses, with -residual only - default is no filter')
    p.add_argument("-traj", dest="traj_file", default=None,
                    help='Read the residual motion from this .csv file (same format as *_trajectory.csv, written by -residual)\n'
                         'instead of the TCL files: sham or simulated motion. Output names begin with Reco_Traj')
    p.add_argument("-traj_match", dest="traj_match", choices=["line", "train"], default="line",
                    help='line  : same line, partition, average and copy (default)\n'
                         'train : same position in the same TR, for the motion of another scan')
    p.add_argument("-tag", dest="tag", default="",
                    help='Text added to the output names of -residual and -traj')
    p.add_argument("-fix", dest="fix", nargs="+", choices=["axes", "order", "borders", "phase", "center", "all", "none"], default=None,
                    help='Geometry of -tcl and -reverse - default is all. A shorter list applies only the named parts:\n'
                         '  axes    : image axes from the header (needed for oblique or non sagittal slabs)\n'
                         '  order   : inv(first) @ matrix for forward -tcl\n'
                         '  borders : partitions before the first acquired one filled along the partitions\n'
                         '  phase   : translation phase on the rotated kspace coordinates\n'
                         '  center  : rotation around the true kspace center\n'
                         '  none    : behaviour of version 0.1.0, to reproduce earlier reconstructions')
    p.add_argument("-no_pocs", dest="use_pocs", action="store_false", default=True,
                    help='Do not use POCS for PF 0 lines if any - default is to use POCS')
    p.add_argument("-nthreads", dest="nthreads", type=int, default=1,
                    help='Number of threads to use for parallel imaging (GRAPPA) - default is 1 (no multithreading)')
    p.add_argument("-device", dest="device", default="cuda:0",
                    help='Device to use (cpu/gpu_id), e.g., cuda:0')
    
    # General options
    p.add_argument("--cuda-visible-devices", dest="cuda", default=None)
    p.add_argument("--headless", dest="headless", action="store_true")
    p.add_argument("--no-headless", dest="no_headless", action="store_true")
    p.add_argument("--numpy-precision", type=int, default=6)
    p.add_argument("--pydev-warn-timeout", dest="pydev_timeout", default=None)
    p.add_argument("-v", "--verbose", dest="verbose", action="store_true")
    # p.add_argument("-h", action="help", help="Show this help message and exit.")
    return p



def main():

    args    = buildArgsParser().parse_args()

    headless = True if args.headless else (False if args.no_headless else None)

    configure_runtime(
        cuda_visible_devices= args.cuda,
        headless            = headless,
        numpy_precision     = args.numpy_precision)
    
    setup_logging(verbose=args.verbose)


    Recon(working_path   = args.working_path,
          Tcl            = args.Tcl,
          Tcl_dir        = args.Tcl_dir,
          reverse_moco   = args.reverse_moco,
          smooth_Tcl     = args.smoothTcl,
          NavMOCO        = args.NavMOCO,
          Nav_file       = args.Nav_file,
          noMOCO         = args.noMOCO,
          no_reacq       = args.no_reacq,
          mv2center      = args.mv2center,
          use_pocs       = args.use_pocs,
          nthreads       = args.nthreads,
          device         = args.device,
          residual       = args.residual,
          clock          = args.clock,
          delay          = args.delay,
          lowpass        = args.lowpass,
          traj_file      = args.traj_file,
          traj_match     = args.traj_match,
          tag            = args.tag,
          fix            = args.fix)
    
if __name__ == "__main__":
    main()