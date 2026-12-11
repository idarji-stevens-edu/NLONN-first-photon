# Python port of the analysis code

Every MATLAB script in [`../code/`](../code/README.md) has a Python counterpart here with the same name, and every function in `../code/functions/` has one in `functions/`. The ports read the same `../data/`, print the same numbers and write CSV files with the same columns to `../results_python/`, keeping `../results/` as MATLAB wrote it.

The numbers in the paper and the thesis come from the MATLAB scripts. The Python port reproduces them exactly (to floating-point precision) where the computation is deterministic. Where a model is trained from random draws or by a different optimiser, it reproduces them within the tolerances listed below. `check_against_matlab.py` compares every file in `../results_python/` with its MATLAB counterpart in `../results/`.

## Requirements

Python 3 with numpy and scipy only. Tested with Python 3.13.2, numpy 2.3.5 and scipy 1.17.1 (scipy 1.11 or later is needed for the `xrtol` option of BFGS).

## Running

From this folder:

1. `python run_all.py` runs every script in the order of `../code/run_all.m`, each in its own process, then `check_against_matlab.py`. With `--quick` it skips the long-running sections (phase layers, masked cameras and thesis comparisons) and the scripts that read their results. The run order matters in the same places as in MATLAB:
   - `comparison_margins.py` runs after the phase layers, the cameras and `ideal_nlonn.py`;
   - `full_training_ideal.py` and `nlonn_split_ideal.py` run after `photon_number.py`;
   - `full_training_margins.py` runs after `three_class_order3.py` and `fourier_plane_phase_layer.py`;
   - `paper_margins.py` runs after `three_class_order3.py`, `full_training_cameras.py` and `full_training_trained_mask.py`.
2. Any single script runs on its own, e.g. `python three_class_order3.py`, provided the scripts whose CSV files it reads have run.
3. `python check_against_matlab.py [file ...]` prints, for each file, the largest difference per column and whether it is within tolerance.

Run times on a 16-core desktop PC, measured with other jobs running, are of the same order as MATLAB's (see [code/README.md](../code/README.md)) for most scripts. The longest are the object-plane layer (1.5 h), the Fourier-plane layer (1.8 h), `masked_cameras.py` (2.2 h), `full_training_trained_mask.py` (3.8 h) and `nlonn_split_comparison.py` (4 h); all of `run_all.py` takes about 15 h, and about 20 min with `--quick`. `full_training_trained_mask.py` needs about 5 GB of memory, as in MATLAB.

The figures are drawn from `../results/` by `../figures/make_figures.py`, unchanged.

## Agreement with MATLAB

Exact (largest difference ≤ 1e-10, in the CSV's own units): every file of the bench scoring (`three_class_order3`, `accuracy_vs_mode_order`, `ten_class_order2`, `photon_number`), the tomography (`tomography_*.csv`), the lens camera and fixed filters, the purity-ranked mask, the ideal NLONN at every mode order and its training history (`ideal_nlonn_*`, `full_training/ideal_nlonn_*`, `nlonn_split/ideal_nlonn_150.csv`), the photon-number curves, the full-training cameras and ten-class models, the amplitude-encoding baseline, every model of the like-to-like comparison (`nlonn_split/comparison.csv`: lens, fixed filter, both phase layers, both masks and the ideal NLONN, which start from no random draws and agree to 3e-11) and `network_figure.mat`. The ideal NLONN's optimiser is deterministic, and it agrees to about 1e-13.

The scripts that only print give the same numbers to every printed digit: `pixel_bound` (22.96 / 54.39 %), `reference_drift_flags` (0/3,150, 57/4,950, 13/7,200, 0/4,000), `crystal_model` (45.5 µm waist, Δk = 66.3 m⁻¹), `paper_margins` (+9.5 / +7.1 pp over the π filter, +6.3 / +2.4 pp over the masked cameras, 44.3 %, 0.40, 84.2 %), `tomography_and_design` (coherence median 0.894, IQR 0.873–0.908; measured/predicted 0.21–1.35, median 0.80) and `nlonn_split_two_photon_check` (70.68 / 72.93 / 71.81 %, 57.49 %).

Within tolerance:

| Output | Why it differs | Tolerance | Observed | MATLAB → Python |
|---|---|---|---|---|
| `object_plane_layer_*.csv` | starting phases from MATLAB's `randn`, which numpy cannot reproduce | 0.05 per image; 0.005 on the training curve | 0.033; 0.002 | 51.5 → 51.2 % (450 test images), 53.0 → 52.9 % (all 3,042) |
| `fourier_plane_layer_*.csv` | as above | 0.05 per image; 0.005 on the training curve | 0.037; 0.0017 | 57.72 → 57.73 %, 59.0 → 59.1 % |
| `masked_camera_images.csv`, trained mask column | greedy pixel search and Adam in single precision; MATLAB's and numpy's matrix products add in a different order, so a near-tie can pick a different pixel | 0.05 per image | 0.022 | 53.8 → 53.7 % (10 pixels, 0.008 % passing, in both) |
| `comparison.csv` | the two phase layers above | 0.5 pp | 0.25 pp | margins over the object-plane layer +4.7 / +2.4 → +5.0 / +2.6 pp, over the trained mask +2.4 → +2.5 pp single shot; the other lines identical |
| `full_training/margins.csv` | the Fourier-plane layer | 0.05 pp | 0.0054 pp | −1.5 / −3.9 pp in both |
| `full_training/trained_mask_all.csv` | trained mask, as above | 0.01 pp | 0.0022 pp (accuracy), 7e-5 pp (passing) | 53.80 / 56.74 % in both (5 pixels); 0.0039 / 0.0041 → 0.0038 / 0.0040 % passing |
| `design_history.csv` | kernel designs from `randn` starts, and MATLAB's `fminunc` against scipy's BFGS, which take different paths (different numbers of iterations, so not compared row by row) | not compared | — | designs at floors 0 / 0.01: 58.1 / 50.3 % in both |
| `class_subset_choice` (prints only) | as above | not checked automatically | ≤ 1.3 pp | {0 2 4 6} 41.0 → 41.0, {2 4 6 7 9} 32.2 → 31.7, {0 2 4 6 7} 34.1 → 32.8, {0 2 4 6 9} 32.9 → 32.9, {2 4 7} 51.8 → 51.8, {0 2 6 7 9} 34.2 → 34.3, {0 2 4 7} 40.2 → 40.2 %; both choose {2 4 7} |

## Notes on the port

- Arrays keep MATLAB's shapes and every reshape is column-major (`order='F'`), so pixel and image indices match MATLAB's. Indices returned by functions are 0-based.
- `functions/matlab_compat.py` holds the MATLAB equivalents the port needs:
  - `RandStream`: MATLAB's `RandStream('mt19937ar','Seed',s)`. Its `rand` equals numpy's `RandomState(s)`, filled column-major, so `rand`, `randperm` and `randi` give MATLAB's draws exactly. `randn` uses numpy's normal draws, which differ from MATLAB's.
  - `imresize` with nearest-neighbour interpolation, `discretize`, `prctile` (numpy's `hazen` percentile), and the top eigenvector in place of `eigs`;
  - reading `.mat` files (integers become doubles, as MATLAB's `double`) and writing tables in `writetable`'s format.
- MATLAB's single-precision arithmetic is kept where the MATLAB code uses it (the trained mask), including its comparisons in double.
- `fminunc` (quasi-Newton) becomes `scipy.optimize.minimize` with BFGS. MATLAB's `record_iterate.m` output function becomes a BFGS callback, so it has no Python file. `fitcknn` (15 neighbours) is written out: Euclidean distance, majority vote, ties to the lowest class.
- Helpers that MATLAB writes inline or as local functions are files in `functions/`: `lit_pixel_basis.py`, `mnist_gray.py`, `fit_race_kernels.py` and `fourier_camera.py`.
