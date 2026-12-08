# Task Placement Optimization of Redundant Robots Using Reliability Maps Under Locked Joint Failures

This repository contains the Python scripts used to generate reliability maps, compare sampling/search strategies, and evaluate task placement for redundant robots under locked-joint failure assumptions.

## Repository scope

The codebase is organized around three main workflows:

1. Reliability-map generation for planar 3R, spatial 4R, and spatial 7R robots.
2. Task-placement optimization on top of the planar 3R reliability map.
3. Physical-experiment trajectory generation for a 7-DOF robot executing a planar task after a locked-joint event.

Most scripts are standalone experiment scripts with parameters defined near the top of each file.

## Files

### Core utilities

- `helper_functions.py`
  Shared kinematics, Jacobian, reliability, plotting, sampling, and geometry helpers used across the repository.

### Planar 3R reliability-map scripts

- `planar3R_reliability_maps_proposed_method.py`
  Main planar 3R reliability-map generation script using the proposed singularity self-motion based method.

- `planar3R_reliability_maps_random_sample.py`
  Baseline planar 3R reliability-map estimation using random sampling.

- `planar3R_reliability_maps_uniformly_sample.py`
  Baseline planar 3R reliability-map estimation using uniform sampling.

### Spatial 4R reliability-map scripts

- `spatial_4r_reliability_maps_proposed_method.py`
  Main spatial 4R reliability-map generation script using the proposed method.

- `spatial_4r_reliability_maps_random_sample.py`
  Spatial 4R baseline using random sampling.

- `spatial_4r_reliability_maps_uniform_sample.py`
  Spatial 4R baseline using uniform sampling.

### Spatial 7R scripts

- `spatial_7r_FTW_estimation_ssm.py`
  Spatial 7R estimation script that samples both position and orientation and evaluates reliability under locked-joint failure combinations.

- `ral_7r_example_orientation_plot.py`
  Visualization helper for plotting orientation samples on the sphere from a precomputed 7R result list file.

### Task-placement scripts

- `task_placement.py`
  Computes a planar 3R reliability map `F`, generates several task/path shapes, performs exhaustive placement search over translation and rotation, and reports placement statistics such as footprint sum, average value, pivot location, and angle.

- `task_placement_CMA_ES.py`
  Alternative task-placement solver using CMA-ES over `(pivot_x, pivot_y, angle_deg)` for the same planar 3R map and reporting the same summary statistics as the exhaustive search script.

### Physical experiment script

- `physical_experiment.py`
  Generates a discrete trajectory between two planar points, switches to a locked-joint compensation mode after a specified failure time, and writes a paste-ready ROS 2 command to `ros2_trajectory_command.txt`.

### Miscellaneous data files

- `requirements.txt`
  Python package list currently tracked in the repository.

- `my_list.txt`
  Local data file included in the repository. Some scripts also expect additional generated list files depending on the experiment setup.

## Installation

Create a Python environment and install the listed dependencies:

```bash
pip install -r requirements.txt
```

The current `requirements.txt` includes:

- `matplotlib`
- `numpy`
- `opencv-python`
- `roboticstoolbox-python`
- `scikit-image`
- `scipy`
- `shapely`
- `spatialmath-python`
- `tqdm`
- `trimesh`

## Dependency note

`task_placement_CMA_ES.py` is documented and structured as a CMA-ES solver, but `requirements.txt` does not currently list a `cma` package. If you plan to run that script, verify the implementation in your local environment and install any missing optimizer dependency first.

## Typical usage

Run any experiment directly, for example:

```bash
python planar3R_reliability_maps_proposed_method.py
python spatial_4r_reliability_maps_proposed_method.py
python task_placement.py
python task_placement_CMA_ES.py
python physical_experiment.py
```

## Script behavior and outputs

### Reliability-map scripts

These scripts typically:

- define robot geometry, joint limits, and joint reliabilities in the script body,
- compute feasible or reliable regions under locked-joint failures,
- compare reliability cases through conditional reliability calculations,
- visualize the resulting workspaces or reliability maps with Matplotlib.

### `task_placement.py`

This script:

- computes or loads cached planar beta-range data from `beta_list_periodic.txt`,
- builds a 2D reliability map over the planar workspace,
- creates several task shapes such as line, triangle, rectangle, circle, and random curves,
- searches over pose candidates and prints CSV-style summary rows,
- displays the task outline and best placement over the reliability map.

### `task_placement_CMA_ES.py`

This script:

- builds the same planar reliability map used in `task_placement.py`,
- optimizes task pose with a CMA-ES style search instead of exhaustive enumeration,
- prints the same metrics as the brute-force script for easier comparison,
- plots the final placement over the reliability field.

### `physical_experiment.py`

This script:

- samples a line segment between two task-space points,
- selects a failure time and locked joint,
- switches from nominal DLS-based IK to reduced-order IK after lock,
- assembles 7-joint configurations for ROS 2 execution,
- writes the final command to `ros2_trajectory_command.txt`.

## Configuration

The main experiment parameters are hard-coded in each script, including:

- link lengths or DH parameters,
- joint reliability values,
- joint constraint ranges,
- sampling counts,
- grid resolution,
- search angle resolution,
- failure timing for the physical experiment.

If you want to reproduce a different robot or scenario, start by editing those constants near the top of the relevant script.

## Notes

- Most scripts are research prototypes rather than packaged modules.
- Several scripts rely on interactive Matplotlib windows via `plt.show()`.
- Some visualization scripts expect precomputed data files that are not generated automatically by every other script.
- Cached files such as `beta_list_periodic.txt` may be created on first run by the task-placement scripts.
