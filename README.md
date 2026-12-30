# pyMocoKit

MRI reconstruction pipeline with retrospective motion correction and option to reverse a prospectively applied correction.
Supports raw data (Siemens `.dat` files) from MPRAGE and T2-SPACE sequences (an extension to diffusion EPI support is planned).

Includes: noise prewhitening, OS removal, iPAT/GRAPPA, non-Cartesian gridding (KbNUFFT), PF/POCS, coil combination, NIfTI export.

## Installation

### Option 1: conda
```bash
conda env create -f environment.yml
conda activate moco
pip install -e .
```

### Option 2: pip
```bash
pip install -e .

# For GPU
pip install -r requirements-gpu.txt
pip install -e ".[gpu]"
```

## Usage

Basic usage:
```bash
mocokit -i /path/to/folder/dat \
    -tcl -td /path/to/tcl_dir \
    -reverse -smooth \
    -orig -center \
    -device cuda:0 \
    --cuda-visible-devices 0 \
    --headless \
    --numpy-precision 6 \
    -v
```

### Parameters

- `-i`: Input directory containing `.dat` files
- `-tcl`: Enable TCL processing
- `-td`: TCL directory path
- `-reverse`: Reverse motion correction
- `-smooth`: Apply smoothing
- `-orig`: Use original kspace (if -reverse option is used and reacquisition data exist, they'll be used!)
- `-orig_noreacq`: Use original kspace (without reacquisition data; -reverse and -orig will be set to True!)
- `-center`: Center reconstruction
- `-residual {noreacq,reacq,both}`: Correct the motion left by the prospective correction (see below; default value: `noreacq`)
- `-clock {local,camera}`: Clock of the TCL frames (default: `local` for `-tcl` and `-reverse`, `camera` for `-residual`)
- `-delay`: Delay in ms added to the time at which the head pose is read (default: 0)
- `-lowpass`: Cut-off (Hz) of a low pass on the tracked poses, with `-residual` only (default: no filter)
- `-traj`: Read the residual motion from a `.csv` file instead of the TCL files (sham or simulated motion)
- `-traj_match {line,train}`: How the rows of the file are given to the readouts (default: `line`)
- `-tag`: Text added to the output names of `-residual` and `-traj`
- `-fix {all,none,axes,order,borders,phase,center}`: Geometry of `-tcl` and `-reverse` (see below; default: `all`)
- `-device`: Specify compute device (e.g., `cuda:0`, `cpu`)
- `--cuda-visible-devices`: Set visible CUDA devices
- `-nthreads` : Set number of threads to use in GRAPPA reconstruction (default: 1)
- `--headless`: Run without GUI
- `--numpy-precision`: Set numerical precision (default: 6)
- `-v`: Verbose output

### Residual (hybrid) correction

For scans already corrected prospectively with one update per TR, or every few readouts. Each readout is corrected with the
tracked pose at its own time relative to the pose applied by the scanner. It needs the `.dat` file, the `*_motion.log` file of
the scan (in the same folder or in the TCL folder) and the TCL files.

```bash
mocokit -i /path/to/folder/dat \
    -tcl -td /path/to/tcl_dir \
    -residual both \
    -orig -orig_noreacq \
    -device cuda:0 --headless -v
```

| Output | Reacquired TRs | Residual correction | Option |
| --- | --- | --- | --- |
| `Reco_noMoco_noreacq.nii` | no | no | `-orig_noreacq` |
| `Reco_noMoco.nii` | yes | no | `-orig` |
| `Reco_Residual_noreacq.nii` | no | yes | `-residual noreacq` |
| `Reco_Residual_reacq.nii` | yes | yes | `-residual reacq` |
| `Reco_Traj_<tag>_noreacq.nii`, `Reco_Traj_<tag>_reacq.nii` | no / yes | from a file | `-traj file.csv -tag <tag>` |

- With `-residual`, `-orig` and `-orig_noreacq` do not turn on `-reverse`. `-reverse`, `-center`, `-smooth` and `-fix` cannot be used.
- `Residual_trajectory.csv` gives the motion used, one row per readout (originals and reacquired copies): line, partition, average, copy
  (0: original, 1: first reacquisition...), TR, echo, time (ms), valid pose, and the 3x4 matrix in mm along the image axes (readout, phase,
  partition) with its origin at the center of the FOV. The matrix brings the current position back to the one it would have without residual motion.
  The same format is read by `-traj`. With the motion of another scan, use `-traj_match train`.
- Clock: the camera time of the frames is tied to the scanner clock with the frames used by the scanner. With `-delay 0`, the
  freshest frame used by an update is taken as acquired at the first readout that it drives. The true delay between camera exposure and use is not
  known from the files: try several values.
- Frames without pose, or identical to the previous one, are left out and counted. The run stops if less than 80 % of the readouts have a valid pose.

### Geometry of `-tcl` and `-reverse`

The motion is applied in the axes of the acquired slab, read from the header. This is made of five parts, all on by default:

- `axes`: rotations and translations are both taken to the image axes of the header (oblique slabs, any partition direction)
- `order`: with forward `-tcl`, poses are referred to the first line with `inv(M_first) M`
- `borders`: when the first partitions are not acquired (partial Fourier, or an average made of the central partitions only), the matrices
  of the first lines are filled along the partitions
- `phase`: the translation phase uses the rotated kspace coordinates
- `center`: the rotation is around the true kspace center

Version 0.1.0 did not have them: it rotated only the translations by the in-plane angle, and took the partitions as sagittal. Images
reconstructed with it can differ, mainly for oblique or transverse slabs. `-fix none` gives that behaviour back.

### Tests

```bash
pytest -p no:cacheprovider
```

The phantom is made of ellipsoids with an analytical kspace (`tests/phantom.py`). `MOCOKIT_TEST_DEVICE=cuda:0` runs the tests on a GPU.

## Requirements

- Python 3.10+
- CUDA-compatible GPU (optional)
- Required packages listed in `environment.yml`

## Citation
If you use this repository, please cite:

> Z. Zariry, F. Lamberton, R. Frost, et al., “ Intra-MRI Head Motion Tracking and Correction: A Quantitative In Vivo Evaluation Framework,”
> NMR in Biomedicine 39, no. 9 (2026): e70368, https://doi.org/10.1002/nbm.70368.

