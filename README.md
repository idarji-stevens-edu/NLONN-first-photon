# All-Optical Neural Network by First-Photon Detection — data and code

Author: Ishan Darji (Stevens Institute of Technology)

Measured data and analysis code behind the numbers and figures of the paper I. Darji, S. Kumar and Y.-P. Huang, *All-Optical Neural Network by First-Photon Detection*, [arXiv:2611.35193](https://arxiv.org/abs/2611.35193).

## Contents

| | |
|---|---|
| `data/` | measured data of the five experiments, and MNIST; the variables are described in [data/README.md](data/README.md) |
| `code/` | MATLAB analysis scripts and `functions/`; [code/README.md](code/README.md) lists the script behind each number and figure of the paper |
| `python/` | Python port of every script in `code/` (numpy and scipy only), for running without MATLAB; see [python/README.md](python/README.md) |
| `results/` | CSV files written by the scripts |
| `figures/` | Python scripts that draw the figures from `results/`, and the figures |

## Requirements

- MATLAB R2025a (R2020b or later should work) with the Optimization, Image Processing, and Statistics and Machine Learning Toolboxes.
- Python 3 with numpy, matplotlib and scipy (figures only).
- Without MATLAB: Python 3 with numpy and scipy runs the Python port in `python/`.

## Running

1. In MATLAB, from `code/`, run `run_all.m` (about 2.5 h on a desktop PC, plus about 5 h for its last two sections, the full-training and like-to-like comparisons) or any single script. `comparison_margins.m` and `paper_margins.m` read the results of the other scripts, so run them after those.
2. From `figures/`, run `python make_figures.py` (Figs. 3–11) and `python make_network_figure.py` (Fig. 1).

The CSV files are committed, so step 2 works without step 1.

Without MATLAB, run `python run_all.py` from `python/` instead of step 1. It writes the same CSV files to `results_python/` (not committed) and compares them with `results/`. The numbers in the paper and the thesis come from the MATLAB scripts. The Python port reproduces them exactly where the computation is deterministic, and within stated tolerances for the models trained from random starts or by a different optimiser; [python/README.md](python/README.md) lists each tolerance and the observed difference.

## Versions

| Tag | Matches |
|---|---|
| `v1` | the preprint, [arXiv:2611.35193v1](https://arxiv.org/abs/2611.35193v1) |
| `thesis` | `v1` plus the comparisons of the PhD thesis: every model trained on all training images (Ch. 5) and on the NLONN's own training digits (App. C); see [code/README.md](code/README.md); and the Python port in `python/` |

`main` is the latest version and matches the current manuscript: the models in the paper's comparisons are trained on all training images, as in the thesis, and Fig. 4 adds the camera for amplitude-encoded digits and its bound. The journal version, which will also be arXiv v2, will be tagged `v2`. To get the data and code of a version, check out its tag, e.g. `git checkout v1`.

## Licence

Code: MIT ([LICENSE](LICENSE)). Data: CC BY 4.0 ([data/LICENSE](data/LICENSE)). MNIST (`data/mnist/`) is from Y. LeCun, C. Cortes and C. J. C. Burges, redistributed under CC BY-SA 3.0.
