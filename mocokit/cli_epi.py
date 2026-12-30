import argparse
import json
import logging
import os


DESCRIPTION = """
    2D EPI reconstruction of Siemens twix (.dat) files: magnitude and phase of every echo (NIfTI).
        Usage:
    mocokit-epi -i run1.dat run2.dat -ref run1_e1.nii run2_e1.nii -o /path/out -spin_echoes 2 -v
    """


def buildArgsParser():

    p = argparse.ArgumentParser(description=DESCRIPTION,
                                formatter_class=argparse.RawTextHelpFormatter)

    p.add_argument("-i", dest="dat", nargs="+", required=True,
                    help='Twix .dat file(s) of 2D EPI runs.')
    p.add_argument("-o", dest="out_dir", required=True,
                    help='Output folder.')
    p.add_argument("-ref", dest="ref", nargs="+", default=None,
                    help='Scanner NIfTI of the first echo of each run, same order as -i: orientation, affine, header.')
    p.add_argument("-stem", dest="stem", nargs="+", default=None,
                    help='Output name of each run, same order as -i (default: .dat file name).')
    p.add_argument("-max_reps", dest="max_reps", type=int, default=None,
                    help='Stop after this many measurements (quick test).')
    p.add_argument("-n_calib", dest="n_calib", type=int, default=10,
                    help='First measurements averaged for the ESPIRiT coil maps - default is 10')
    p.add_argument("-chunk", dest="chunk", type=int, default=32,
                    help='Measurements read from the file at once - default is 32')
    p.add_argument("-workers", dest="workers", type=int, default=16,
                    help='Processes running pygrappa - default is 16')
    p.add_argument("-lamda", dest="lamda", type=float, default=0.2,
                    help='GRAPPA Tikhonov regularization (pygrappa) - default is 0.2')
    p.add_argument("-nthreads", dest="nthreads", type=int, default=8,
                    help='Threads for FFTs in the main process - default is 8')
    p.add_argument("-no_drift", dest="drift", action="store_false",
                    help='Do not remove the B0 frequency drift measured on the navigators')
    p.add_argument("-spin_echoes", dest="spin_echoes", type=int, nargs="+", default=[],
                    help='Echoes (1-based) that are spin echoes, e.g. 2 for GE-SE: the drift phase is refocused at their centre')
    p.add_argument("-qc_only", dest="qc_only", action="store_true",
                    help='Only recompute the quality numbers of existing outputs (needs -stem and -ref)')
    p.add_argument("-v", "--verbose", dest="verbose", action="store_true")
    return p


def main():

    args = buildArgsParser().parse_args()
    for opt in ("ref", "stem"):
        if getattr(args, opt) is not None and len(getattr(args, opt)) != len(args.dat):
            raise SystemExit(f"-{opt} needs one value per .dat file")

    # one BLAS thread per GRAPPA process; FFT threads in the main process (set before numpy is imported)
    os.environ["OMP_NUM_THREADS"] = str(args.nthreads)
    for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"

    from .logconfig import setup_logging
    from .epi2d import recon_epi2d, quality, write_json
    setup_logging(verbose=args.verbose)
    for h in logging.getLogger().handlers:                  # pygrappa logs every call at INFO level
        h.addFilter(lambda r: 'pygrappa' not in r.pathname)

    for k, dat in enumerate(args.dat):
        if args.qc_only:
            stem = args.stem[k] if args.stem else os.path.splitext(os.path.basename(dat))[0]
            path = os.path.join(args.out_dir, stem + "_recon.json")
            qc = {}
            if os.path.exists(path):
                with open(path) as f:
                    qc = json.load(f)
            qc.update(quality(args.out_dir, stem, args.ref[k] if args.ref else None), dat=os.path.basename(dat))
            write_json(qc, path)
            continue
        recon_epi2d(dat, args.out_dir,
                    ref_nifti   = args.ref[k] if args.ref else None,
                    max_reps    = args.max_reps,
                    n_calib     = args.n_calib,
                    chunk       = args.chunk,
                    workers     = args.workers,
                    lamda       = args.lamda,
                    stem        = args.stem[k] if args.stem else None,
                    drift       = args.drift,
                    spin_echoes = tuple(e - 1 for e in args.spin_echoes))


if __name__ == "__main__":
    main()
