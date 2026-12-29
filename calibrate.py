#!/usr/bin/env python3
"""Calibrate a camera from checkerboard photographs.

This is the command-line version of ``calibration-pipeline.ipynb``: it checks
that the calibration images share one resolution, detects the checkerboard
inner corners in each image, displays the first detections, solves for the
intrinsic matrix together with the distortion coefficients, prints the full
calibration statistics, and saves the intrinsic matrix to ``K.txt``.
"""

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
DETECT_SCALE = 0.5  # detect on a half-size copy; refine corners at full resolution
DISPLAY_MAX_DIM = 1600  # shrink displayed images so the windows fit on screen
DISPLAY_COUNT = 2  # show at most this many detected images
MIN_CALIBRATION_IMAGES = 3  # at least three board poses are needed to solve for K


class CalibrationError(RuntimeError):
    """A fatal, user-facing calibration problem."""


def positive_float(value):
    """argparse type: a finite, strictly positive float."""
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid float value: {value!r}")
    if not np.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError(f"value must be positive, got {value!r}")
    return number


def pattern_value(value):
    """argparse type: an integer of at least 2 (a checkerboard axis length)."""
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid integer value: {value!r}")
    if number < 2:
        raise argparse.ArgumentTypeError(f"pattern dimensions must be at least 2, got {value!r}")
    return number


def discover_images(image_dir):
    """Return the sorted image files in *image_dir*, or raise CalibrationError."""
    if not image_dir.exists():
        raise CalibrationError(f"Image directory does not exist: {image_dir}")
    if not image_dir.is_dir():
        raise CalibrationError(f"Image directory is not a directory: {image_dir}")

    paths = sorted(
        p for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not paths:
        raise CalibrationError(
            f"No images ({', '.join(sorted(IMAGE_EXTENSIONS))}) found in {image_dir}"
        )
    return paths


def check_images(paths):
    """Verify that every readable image shares one resolution.

    Returns ``(image_size, readable_paths)`` where ``image_size`` is
    ``(width, height)``. Unreadable files are reported and skipped.
    """
    print("Found", len(paths), "images\n")

    sizes = {}
    readable_paths = []
    for path in paths:
        img = cv2.imread(str(path))
        if img is None:
            print(f"Warning: could not read {path.name}; skipping it", file=sys.stderr)
            continue
        if img.ndim < 2 or img.shape[0] == 0 or img.shape[1] == 0:
            print(f"Warning: {path.name} has no pixel data; skipping it", file=sys.stderr)
            continue
        height, width = img.shape[:2]
        sizes.setdefault((width, height), []).append(path.name)
        readable_paths.append(path)

    if not readable_paths:
        raise CalibrationError("None of the images could be read; nothing to calibrate with")

    print("Distinct sizes as OpenCV loads them:")
    for (width, height), names in sorted(sizes.items()):
        print(f"  {width}x{height}  ->  {len(names)} images")

    if len(sizes) > 1:
        details = ", ".join(
            f"{width}x{height} ({len(names)} images)"
            for (width, height), names in sorted(sizes.items())
        )
        raise CalibrationError(
            "All calibration images must share one resolution; found: " + details
        )

    return next(iter(sizes)), readable_paths


def detect_corners(paths, pattern):
    """Detect and refine the inner corners in every readable image.

    Returns ``(ok_paths, objpoints, imgpoints)``. Images in which the board
    is not found are reported and skipped. Board points are expressed in
    units of one square; they are scaled to millimetres before calibration.
    """
    cols, rows = pattern
    expected = cols * rows
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    # Board corners in 3D, in units of ONE SQUARE: (0,0,0), (1,0,0), ... (5,8,0).
    # We multiply by the real square size later; it only affects the translation scale.
    objp = np.zeros((expected, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)

    ok_paths, objpoints, imgpoints = [], [], []

    for path in paths:
        name = path.name
        img = cv2.imread(str(path))
        if img is None:
            print(f"Warning: could not read {name}; skipping it", file=sys.stderr)
            continue
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, None, fx=DETECT_SCALE, fy=DETECT_SCALE,
                           interpolation=cv2.INTER_AREA)

        found, corners = cv2.findChessboardCorners(small, pattern, flags)
        if not found or corners is None:
            print(f"{name:28s} NOT FOUND")
            continue

        corners = np.asarray(corners, dtype=np.float32).reshape(-1, 2)
        if corners.shape[0] != expected:
            print(f"{name:28s} UNEXPECTED CORNER COUNT ({corners.shape[0]}); skipping it")
            continue

        # Map corners back to full-resolution pixel coordinates (pixel-centre convention),
        # then refine to sub-pixel accuracy on the full-resolution image.
        c0 = ((corners + 0.5) / DETECT_SCALE - 0.5).astype(np.float32)
        try:
            c1 = cv2.cornerSubPix(
                gray, c0.reshape(-1, 1, 2).copy(), (15, 15), (-1, -1), criteria
            )
        except cv2.error as exc:
            print(f"Warning: sub-pixel refinement failed for {name} ({exc}); skipping it",
                  file=sys.stderr)
            continue

        c1 = np.asarray(c1, dtype=np.float32).reshape(-1, 2)
        shift = np.linalg.norm(c1 - c0, axis=1).mean()
        print(f"{name:28s} found {expected} corners   mean sub-pixel shift {shift:.2f} px")

        ok_paths.append(path)
        objpoints.append(objp.copy())
        imgpoints.append(np.asarray(c1, dtype=np.float32))

    print(f"\nDetected in {len(ok_paths)} of {len(paths)} images")

    if len(ok_paths) < MIN_CALIBRATION_IMAGES:
        raise CalibrationError(
            f"Only {len(ok_paths)} image(s) contain a detectable "
            f"{cols}x{rows} checkerboard; at least {MIN_CALIBRATION_IMAGES} "
            "images from different viewpoints are needed to solve for K. "
            "Check that the whole board is visible, sharp, and evenly lit "
            "in each photograph."
        )

    return ok_paths, objpoints, imgpoints


def show_detections(ok_paths, imgpoints, pattern, no_display):
    """Show up to DISPLAY_COUNT images with their detected corners drawn on.

    Press any key in an image window to move on to the next one. Display is
    skipped (with a warning) on headless machines, and any GUI failure is
    reported without aborting the calibration.
    """
    if no_display:
        return
    if sys.platform.startswith("linux") and not (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    ):
        print(
            "Warning: no display detected; skipping image display "
            "(run with a graphical session, or pass --no-display).",
            file=sys.stderr,
        )
        return

    shown = 0
    try:
        for path, corners in zip(ok_paths, imgpoints):
            if shown >= DISPLAY_COUNT:
                break
            img = cv2.imread(str(path))
            if img is None:
                print(f"Warning: could not read {path.name} for display; skipping it",
                      file=sys.stderr)
                continue

            height, width = img.shape[:2]
            scale = min(1.0, DISPLAY_MAX_DIM / max(width, height))
            vis = (
                img.copy()
                if scale == 1.0
                else cv2.resize(img, None, fx=scale, fy=scale,
                                interpolation=cv2.INTER_AREA)
            )
            vis_corners = (
                np.asarray(corners, dtype=np.float32).reshape(-1, 2) * scale
            ).reshape(-1, 1, 2)
            cv2.drawChessboardCorners(vis, pattern, vis_corners, True)

            window = path.name
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
            cv2.imshow(window, vis)
            cv2.waitKey(0)  # press any key to continue
            cv2.destroyWindow(window)
            shown += 1
    except cv2.error as exc:
        print(f"Warning: image display failed ({exc}); continuing without it",
              file=sys.stderr)
    finally:
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass


def calibrate(objpoints, imgpoints, square_mm, image_size):
    """Solve for the intrinsics. Returns (rms, K, dist, std_intrinsic)."""
    obj_mm = [o * square_mm for o in objpoints]
    try:
        (rms, K, dist, _rvecs, _tvecs,
         std_intrinsic, _std_extrinsic, _per_view) = cv2.calibrateCameraExtended(
            obj_mm, imgpoints, image_size, None, None
        )
    except cv2.error as exc:
        raise CalibrationError(f"OpenCV calibration failed: {exc}") from exc

    K = np.asarray(K, dtype=np.float64)
    dist = np.asarray(dist, dtype=np.float64).ravel()
    std_intrinsic = np.asarray(std_intrinsic, dtype=np.float64).ravel()

    if K.shape != (3, 3) or not np.all(np.isfinite(K)):
        raise CalibrationError(f"Calibration returned an invalid intrinsic matrix:\n{K}")
    if dist.size < 5 or not np.all(np.isfinite(dist[:5])):
        raise CalibrationError(f"Calibration returned invalid distortion coefficients: {dist}")
    if std_intrinsic.size < 9 or not np.all(np.isfinite(std_intrinsic[:9])):
        raise CalibrationError("Calibration did not return usable parameter uncertainties")

    return float(rms), K, dist, std_intrinsic


def print_results(rms, K, dist, std_intrinsic, image_size):
    """Print the calibration statistics, as in the notebook's output cell."""
    width, height = image_size
    names = ["fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3"]
    vals = [K[0, 0], K[1, 1], K[0, 2], K[1, 2], *dist[:5]]

    if K[1, 1] == 0:
        raise CalibrationError("Calibration returned a zero focal length fy")

    print(f"RMS reprojection error: {rms:.3f} px\n")
    for name, value, std in zip(names, vals, std_intrinsic[:9]):
        print(f"{name:3s} = {value:12.4f}   +/- {std:.4f}")

    print(f"\nPrincipal point offset from image centre: "
          f"dx = {K[0, 2] - width / 2:+.1f} px, dy = {K[1, 2] - height / 2:+.1f} px")
    print(f"fx/fy = {K[0, 0] / K[1, 1]:.4f}")
    print(f"Horizontal field of view: "
          f"{np.degrees(2 * np.arctan(width / (2 * K[0, 0]))):.1f} deg")


def save_intrinsic(K, output_path):
    """Save the 3x3 intrinsic matrix as plain text (loadable with np.loadtxt)."""
    try:
        if str(output_path.parent) not in ("", "."):
            output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(output_path, K, fmt="%.8f")
    except OSError as exc:
        raise CalibrationError(
            f"Could not save the intrinsic matrix to {output_path}: {exc}"
        ) from exc
    print(f"Saved intrinsic at {output_path}")


def build_parser():
    parser = argparse.ArgumentParser(
        description="Calibrate a camera from checkerboard photographs: "
                    "detect the board corners, solve for the intrinsic "
                    "matrix K and distortion coefficients, and save K."
    )
    parser.add_argument(
        "image_dir", type=Path,
        help="folder containing the calibration images "
             "(all must share one resolution)",
    )
    parser.add_argument(
        "--square-mm", type=positive_float, default=22.50, metavar="MM",
        help="measured side length of one checkerboard square, in millimetres "
             "(default: 22.5; measure your printed sheet - it does not change "
             "K, only the metric scale of the recovered translations)",
    )
    parser.add_argument(
        "--pattern", nargs=2, type=pattern_value, default=[6, 9],
        metavar=("COLS", "ROWS"),
        help="checkerboard inner-corner pattern (default: 6 9, i.e. a 7x10 "
             "board of squares)",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("K.txt"), metavar="FILE",
        help="file to save the intrinsic matrix to (default: K.txt)",
    )
    parser.add_argument(
        "--no-display", action="store_true",
        help="do not display images with detected corners (for headless runs)",
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    pattern = tuple(args.pattern)

    try:
        paths = discover_images(args.image_dir)
        image_size, readable_paths = check_images(paths)
        ok_paths, objpoints, imgpoints = detect_corners(readable_paths, pattern)

        show_detections(ok_paths, imgpoints, pattern, args.no_display)

        rms, K, dist, std_intrinsic = calibrate(
            objpoints, imgpoints, args.square_mm, image_size
        )
        print_results(rms, K, dist, std_intrinsic, image_size)
        print()
        save_intrinsic(K, args.output)
    except CalibrationError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except cv2.error as exc:
        print(f"Error: OpenCV failed: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
