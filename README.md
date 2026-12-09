# DTwinGP7

Software for a vision-guided pick-and-place cell built around a Yaskawa GP7 robot and its digital
twin. It runs the physical and simulated cell, captures and checks the image dataset, calibrates the
camera to the robot, renders calibration-anchored synthetic training images, packages detector
training runs and analyzes the trial records.

The repository accompanies the article "Calibration-Anchored versus Wide-Range Synthetic Training Data
for Vision-Based Pick-and-Place: Paired Physical Trials in a Digital-Twin Robot Cell". The data of
the article, including the trained detector weights, are on Zenodo:
https://doi.org/10.5281/zenodo.24936049.

## The cell

- Yaskawa GP7 robot with a YRC1000 controller, driven over the High-Speed Ethernet Server (HSE)
  protocol.
- Pneumatic parallel-jaw gripper.
- Intel RealSense D455 camera fixed above the feeding table (eye-to-hand).
- YOLOv8s-seg instance segmentation (Ultralytics) for five box-shaped part classes.
- Digital twin: URDF kinematics with a closed-form inverse-kinematics solver, Open3D and Qt
  viewports, and joint telemetry that mirrors the real robot.

## Layout

| Path | Contents |
|---|---|
| `src/calibration/` | Eye-to-hand calibration of the D455 and the GP7 |
| `src/cell/` | Cell configuration schema |
| `src/orchestrator/` | Trial orchestration, robot backends (HSE and simulation), kinematics, safety checks, viewports |
| `src/perception/` | Camera, detector and part localization (RGB-D, plane and fusion modes) |
| `src/synthgen/` | Scene sampler, BlenderProc renderer, automatic labels, failure miner and budget allocation |
| `src/training/` | Portable training packages and the selection of trained runs |
| `src/logging/`, `src/utils/` | Trial records and shared helpers |
| `scripts/` | Command-line entry points, numbered by workflow step |
| `tools/` | Controller diagnostics, touch test and blinded campaign runner |
| `config/` | Cell layout, experiment settings, calibration, pose lists and generator profile |
| `models/` | Robot, cell and part meshes, the part textures used for rendering, and the three deployed detector checkpoints |
| `examples/` | Example robot job and app program |
| `tests/` | Test suite (pytest) |

## Installation

Python 3.10 or later is required.

```
pip install -r requirements.txt
```

The camera driver (`pyrealsense2`) is needed only with a D455 attached; simulation and tests run
without it. Rendering runs in a separate environment with BlenderProc 2.8.0 (Blender 4.2.1), and
training runs on a Linux GPU machine with Ultralytics.

The three deployed detector checkpoints are in `models/`. They are the same files as in
`weights.zip` of the Zenodo record:

| File | Zenodo file | Trained on |
|---|---|---|
| `models/e2_seed1_best.pt` | `DTwinGP7-data/weights/real_only/seed1/best.pt` | Real images only |
| `models/e3_anchored.pt` | `DTwinGP7-data/weights/anchored_k4/seed2/best.pt` | Real images and the anchored synthetic set (kappa 4) |
| `models/e3_wide.pt` | `DTwinGP7-data/weights/wide_range/seed2/best.pt` | Real images and the wide-range synthetic set |

`config/experiment.yaml` points to `models/e2_seed1_best.pt`; `--model-path` selects another file.

## Usage

Tests (no robot or camera needed):

```
pytest tests -q
```

Desktop app with the digital twin (a cell can also be loaded from the File menu):

```
python scripts/16_app_qt.py --config config/cell_layout.yaml
```

### Physical cell

Print the ChArUco board made by `scripts/26_make_charuco_board.py` at full scale, then measure a
square and a marker of the print. The robot holds the board during the hand-eye calibration, which
uses the measured sizes. The result goes to `config/calibration/`, and `--bootstrap B` adds its
uncertainty:

```
python scripts/02_run_calibration.py --cell-config config/cell_layout_real.yaml --hse-ip <controller-ip> \
    --squares 7 5 --square-mm <measured> --marker-mm <measured>
```

Run the trials over a pre-drawn pose list, so that the outcomes of two detectors pair pose by pose.
`--confirm-each-trial` waits for the operator to place each part and records the operator's verdict;
use it whenever a person places the parts:

```
python scripts/03_run_experiment.py --mode real --backend hse --hse-ip <controller-ip> \
    --pose-list config/pose_lists/hard_v2.csv --depth-mode rgbd --confirm-each-trial \
    --model-path models/e3_anchored.pt --save-frames --session-id <session> --operator-id <id>
```

`tools/run_blinded_campaign.py` runs several arms over one pose list in blinded, randomized blocks;
its docstring shows a full command. Paired analysis of two arms (McNemar's exact test on the
discordant pairs):

```
python scripts/04_analyze_results.py --csv <arm A CSVs> --paired-with <arm B CSVs>
```

### Synthetic data

Rendering runs in the BlenderProc environment; the other two steps run in the repository
environment. `--kappa` sets the width of the anchored ranges and has no default.

```
python scripts/20_generate_synth.py --mode anchored --kappa 4 --n 3000 --seed 0 --out data/synth/anchored_k4
blenderproc run src/synthgen/render_blenderproc.py -- \
    --scenes data/synth/anchored_k4/specs --out data/synth/anchored_k4/render
python scripts/20_generate_synth.py --make-labels --out data/synth/anchored_k4 --val-frac 0
```

`--mode blind` gives the wide-range recipe, and `--ablation <factor>` the single-factor sets of E5.
`scripts/21_mine_failures.py` and the `--from-failures` and `--control-for` options of
`20_generate_synth.py` run the failure-driven update and its control.

### Training

`scripts/23_launch_retrain.py` builds a portable package that holds the images, the labels, the
frozen training recipe and a copy of the runner (`train.py`). Its docstring gives examples for E3
and E4. On the GPU machine, inside the package:

```
python -m pip install -r requirements-training.txt
python train.py --dry-run
python train.py --device 0
```

`scripts/select_trained_models.py` applies the selection rules to the returned packages.

## Data on Zenodo

- The color images of the record are lossless WebP. The dataset scripts read PNG and JPEG, so
  convert the images to PNG first; the pixels stay the same.
- The trial CSVs have the columns written by `src/logging/logger.py` plus `detector` and
  `called_class`, and `scripts/04_analyze_results.py` reads them as they are.
- The synthetic sets come as scene specs, labels and render manifests. The `specs/manifest.json`
  of each set records its mode, kappa, seed, scene count and ablation factor. With these options,
  the first step above draws the same scene specs again. Render them with the second step, into a
  new output directory.
- The render manifests record the hash of the generator code (`code_sha256`). The sets were
  rendered with code whose hash begins with `cf2a1cf0376937a8`. The generator files of this
  release differ from that code only in comments, docstrings and messages, so a new render records
  another hash.
- Commit hashes in the record (`code_commit` in `cell/runs.csv`, the run metadata and the render
  manifests) refer to the development history of this code, which is not published. This release
  is the code of the E3 and E4 sessions, prepared for publication. Comments and messages were
  edited, a few defaults, file names, paths and checks were changed, and the development notes
  were removed. For example, `scripts/fit_hard_profile.py` reads the folder layout of the record.
  The E2 sessions ran on earlier versions of the same code.
- "Hard" in comments and in the names `hard_v2.csv`, `hard_profile.py` and `fit_hard_profile.py`
  refers to the target condition of the article (sessions e2-target-1 and e2-target-2, E3 and E4).

## License

GNU Affero General Public License v3.0 (see `LICENSE`). The detector runs on Ultralytics YOLO,
which is also licensed under the AGPL-3.0. The checkpoints in `models/` derive from Ultralytics
YOLOv8s-seg and are licensed under the AGPL-3.0. The GP7 link meshes in `models/gp7_links/` come
from the ROS-Industrial package `motoman_gp7_support` and keep its BSD-3-Clause license (see
`models/gp7_links/LICENSE`).

## Funding

This research was funded by the research project QG.26.111 of Vietnam National University, Hanoi.

## Citation

If you use this software, please cite the article above and the data record:
Pham MQ, Jung SC, Pham TM, Do N, Hoang MV (2026) DTwinGP7-data, version 1.0.0. Zenodo.
https://doi.org/10.5281/zenodo.24936049
