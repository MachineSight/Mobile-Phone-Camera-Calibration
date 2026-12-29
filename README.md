# Calibrating a Mobile Phone Camera

This repository contains the accompanying code for the tutorial
**[Calibrating a Mobile Phone Camera](https://machinesight.github.io/posts/camera-calibration)**
on the MachineSight blog.

Knowing a camera's intrinsic matrix $K$ — its focal lengths $f_x, f_y$ and
principal point $c_x, c_y$ — together with its lens distortion coefficients,
is the foundation for tasks such as 3D reconstruction. This project shows how
to measure those parameters for a mobile phone camera using nothing more than
the phone itself, a checkerboard printed on A4 paper, the Open Camera app,
and OpenCV.

## How it works

1. **Check the images** — every photograph must share one resolution
   (here, $3072 \times 4080$), otherwise there is no single $K$ to find.
2. **Detect the corners** — the $6 \times 9 = 54$ inner corners of a
   $7 \times 10$ checkerboard are detected in each photograph and refined to
   sub-pixel accuracy.
3. **Solve for $K$** — because the board points lie on a plane ($Z = 0$ in
   board coordinates), each photograph gives a homography. Zhang's method
   turns these homographies into an initial estimate of $K$, and non-linear
   refinement of the reprojection error — including the five distortion
   coefficients $(k_1, k_2, p_1, p_2, k_3)$ — produces the final result.

## Repository contents

| File / folder | Description |
|---|---|
| `calibrate.py` | Command-line calibration pipeline (see Usage below). |
| `calibration-pipeline.ipynb` | The same pipeline as a Jupyter notebook, step by step. |
| `calib_images/` | The 24 example calibration photographs used in the tutorial. |
| `K.txt` | Created by running the script; holds the recovered intrinsic matrix. |

## Requirements

- Python 3.10 or newer
- [OpenCV](https://opencv.org/) (`opencv-python`)
- NumPy

```bash
pip install -r requirements.txt
```

## Usage

```bash
python calibrate.py calib_images
```

The script will:

1. verify that all images in the folder share one resolution,
2. detect the checkerboard corners in each image (printing the mean
   sub-pixel refinement shift per image),
3. display the first two images with the detected corners drawn on them —
   press any key in an image window to continue,
4. solve for the intrinsics and print the full calibration statistics
   (reprojection error, $f_x, f_y, c_x, c_y$, the distortion coefficients
   with their uncertainties, the principal-point offset, and the horizontal
   field of view), and
5. save the intrinsic matrix to `K.txt`:


### Options

```
python calibrate.py IMAGE_DIR [--square-mm MM] [--pattern COLS ROWS]
                              [--output FILE] [--no-display]
```

| Option | Default | Meaning |
|---|---|---|
| `IMAGE_DIR` | *(required)* | Folder holding the calibration images. |
| `--square-mm` | `22.5` | Measured side length of one square, in millimetres. Measure your printed sheet! (The tutorial's pattern is drawn at 25 mm but measured 22.5 mm after printing.) This does not change $K$; it only sets the metric scale of the recovered translations. |
| `--pattern` | `6 9` | Inner-corner pattern, columns × rows. Use `6 9` for a board of 7×10 squares. |
| `--output` | `K.txt` | Where to save the intrinsic matrix, as a plain-text $3 \times 3$ matrix loadable with `np.loadtxt`. |
| `--no-display` | off | Do not open image windows (useful on headless machines). |

## Example output

For the photographs in `calib_images/`, the calibration gives an RMS
reprojection error of 0.804 px and:

```
fx  =    3325.2897   +/- 8.1579
fy  =    3341.3834   +/- 8.1491
cx  =    1564.3366   +/- 2.8964
cy  =    2044.8771   +/- 2.7520
k1  =       0.2705   +/- 0.0057
k2  =      -1.0071   +/- 0.0653
p1  =      -0.0012   +/- 0.0004
p2  =       0.0026   +/- 0.0004
k3  =       0.4765   +/- 0.2195
```

See the [tutorial](https://machinesight.github.io/posts/camera-calibration)
for a discussion of what these numbers mean, including their limitations.

## Taking your own photographs

Briefly (details in the [tutorial](https://machinesight.github.io/posts/camera-calibration)):

- Download `checkerboard_6x9_25mm_A4.pdf` and print to actual size.

- Firmly attach the printed pattern to a flat board.

- Photograph the board with the **Open Camera** app so that resolution,
  focus, exposure and white balance stay fixed between shots — a default
  camera app may change them from image to image, and then there is no
  single $K$ to find.
- Mount the printed sheet **flat** on a rigid surface; the calibration
  assumes all board points lie on one plane.
- Take ~20 photographs from varied distances, tilts and rolls, keeping the
  **whole board in frame**, sharp and evenly lit — and push the board
  towards the edges and corners of the image, where the distortion that
  calibration must describe is largest.

## Licence

The code in this repository is provided for educational use alongside the
tutorial above.
