# Ground-plane experiment

This is a small experimental extension, not a requirement attributed to the project report.
It projects existing YOLO boxes from cameras 1 and 2 onto a common plane. It does not
train a detector, triangulate stereo points, track people, or update agent identity beliefs.

## Inputs and coordinates

- Use the existing 12-instant development sample and cached `nano_1280.json` predictions.
- Default confidence is 0.25; evaluation-only box matching uses IoU 0.5.
- `download_calibration.py` selectively downloads four XML files and the original README
  from the official archive. Source paths and SHA-256 hashes are saved beside them.
- The archive README specifies an X-first 480 by 1440 grid with 2.5 cm spacing:
  `X = -3 + 0.025 * (positionID % 480)`, `Y = -9 + 0.025 * (positionID // 480)` in meters.
  Parentheses and integer row division make the README's shorthand unambiguous.
- Use `intrinsic_zero` because the supplied images have already been undistorted.
  Extrinsic translations are in centimeters and are converted to meters.
- `H = K [R[:,0], R[:,1], t]` projects the plane Z=0 into an image. Its inverse
  maps a pixel ray onto that plane. Neither a reconstructed 3D body nor stereo disparity is used.

The older [official toolkit script](https://github.com/Chavdarova/WILDTRACK-toolkit/blob/master/intersecting_area.py)
contains an origin of `(-300, -90, 0)` in centimeters, inconsistent with the archive README.
This implementation follows the archive README's (-3, -9) meters. Small discrepancies
between projected positions and annotated box bottoms provide a consistency check;
they are not an independent measurement of camera calibration accuracy.

## Assumptions and limits

The center of a box's bottom edge estimates the person's footpoint. This can be wrong
under occlusion, unusual box extent, or a non-ground surface such as stairs.
Boxes within two pixels of a side or the bottom image edge are conservatively withheld;
the margin is configurable. A box touching the top alone can still have visible feet.
The filter does not detect all occlusion or truncation.
Invalid or backward ground intersections are withheld. Valid estimates outside the grid
remain in JSON and the inspection table but are omitted from the fixed-extent map.
Such detections are not automatically false positives.

Green image crosses use annotated positionID coordinates, not YOLO output. The numerical
world-image-world round trip only tests algebra. GT box-bottom error includes annotation
rectangle conventions and is not a pure calibration residual.

YOLO errors are measured against reference positions only for one-to-one IoU matches.
Cross-camera distances use those existing reference IDs solely in the evaluation harness.
This is not a predicted cross-camera matcher. Hard misses and unmatched boxes are excluded
from these conditional statistics. Agents and the TupleCentre never receive these labels.

## Recorded development results

12 instants, 24 images, 521 annotated observations and 535 detections:

| Diagnostic | Count | Median | 90th percentile |
|---|---:|---:|---:|
| GT box-bottom estimate to annotated ground position | 502 | 0.098 m | 0.178 m |
| IoU-matched YOLO estimate to annotated ground position | 329 | 0.254 m | 0.625 m |
| C1–C2 estimates paired by evaluation GT identity | 100 | 0.539 m | 0.930 m |

29 detector boxes are withheld at image borders. Of the remaining 506 projections,
392 are inside the annotation grid and 114 outside. The algebraic round-trip maximum
is approximately 1.2e-12 m. These are exploratory, correlated development observations,
not an untouched benchmark or evidence for a universal matching threshold.

## Run

From the project directory, using the existing optional detection environment:

```powershell
.\.venv\Scripts\python.exe download_calibration.py
.\.venv\Scripts\python.exe geometry_demo.py --all
Start-Process .\results\geometry\index.html
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The calibration files are already present after the first run; downloading again is
unnecessary. No model inference runs during `geometry_demo.py`.
Use `--frame 360 --output results/geometry_frame360` for a single instant.
Reports and `projection.json` are regenerated in the output directory.

`geometry.py` contains projection math; `geometry_demo.py` joins the cached experiment
inputs and computes diagnostic statistics; `geometry_view.py` builds the offline HTML.
Optional NumPy tests are skipped if only the standard-library environment is available.

Next: evaluate a small distance-based candidate generator, including nearby different
people and abstention for ambiguous pairs. Keep GT labels exclusively for evaluation.
Fine-tuning should follow a separate annotation audit and fixed temporal split.
