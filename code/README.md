# Scripts behind the numbers and figures of the paper

The numbers are those of the current manuscript (see Versions in the [main README](../README.md)). For the preprint, arXiv v1, use the tag `v1`; it trained the fixed filters and masks on 3,000 images per class and the ideal NLONN on 1,000.

## Numbers

Run each script from this folder in MATLAB. Each prints the numbers below and writes its CSV files to `../results/`. Each script has a Python counterpart of the same name in [`../python/`](../python/README.md). The slow scripts are `object_plane_phase_layer.m` (~25 min), `fourier_plane_phase_layer.m` (~45 min) and `full_training_trained_mask.m` (~2.2 h).

| Paper | Number | Script |
|---|---|---|
| Sec. III B | 0.02–720 counts/ms; ≤ 7×10⁻³ photons per pulse | `three_class_order3.m` |
| Sec. IV A | 56.2 ± 2.3 % single shot; 53.9 ± 1.4 % over 100 µs trials (median 643 per image) | `three_class_order3.m` |
| Sec. IV A, Fig. 3a | one-photon confusion matrix (0.73, 0.21, 0.67 on the diagonal; standard errors ≤ 0.03); kernel naming 4 the dimmest on every class | `three_class_order3.m` |
| Sec. IV A, App. B | training 54.9 ± 2.4 %, the same under nested 5-fold CV; same choice among all 48 masks | `three_class_order3.m` |
| Sec. IV A, App. C, Figs. 3b, 10 | several photons per decision (naive Bayes): NLONN 53.9 / 69.7 ± 1.4 / 75.3 ± 1.8 % at 1 / 10 / 100 photons; ten-photon confusion matrix (0.77, 0.57, 0.75 on the diagonal); a click of the kernel naming 4 is 4.0 times more likely from a four than from a two, and 3.3 times more likely than from a seven; exact kernel probabilities by 15 nearest training digits 78.9 % (measured) | `photon_number.m` |
| App. C, Fig. 10 | ideal NLONN 76.0 → 85.7 % from 1 to 100 photons | `full_training_ideal.m` (after `photon_number.m`) |
| App. C | ideal NLONN's exact kernel probabilities by 15 nearest training digits 84.2 % | `paper_margins.m` |
| Sec. V A, Fig. 5 | order ≤ 1: 46.0 / 45.2 %; order ≤ 2: 49.6 / 48.3 % | `accuracy_vs_mode_order.m` |
| Sec. V B | ten classes: 18.0 ± 2.4 % single shot, 17.3 ± 0.7 % over trials | `ten_class_order2.m` |
| Sec. IV B, Fig. 4 | paired margins over the lens (+14.9 / +12.6 pp), the object-plane layer (+4.7 / +2.4) and the Fourier-plane layer (−1.5 / −3.9) | `comparison_margins.m` |
| Sec. IV B, Fig. 4 | margins over the fixed π filter (+9.5 / +7.1 pp) and the masked cameras (+6.3, +2.4) | `paper_margins.m` (after the `full_training_*.m` scripts) |
| Sec. IV B, App. A, Fig. 4 | amplitude-encoded camera: trained on all training images 53.5 %, its bound 54.4 % (fitted on the 450 test images) | `amplitude_map_baseline.m` |
| Sec. IV B | paired margins over the amplitude-encoded camera (+2.7 / +0.4 pp) and its bound (+1.8 / −0.6) | `full_training_margins.m` |
| Sec. III A, App. B | fiber mode of about 45 µm waist in the crystal; phase mismatch Δk ≈ 66 m⁻¹ at which HG00 converts a blank signal best | `crystal_model.m` |
| Sec. IV B, V A, App. B, Figs. 4, 5, 9b | ideal NLONN on the 450 test images: 55.1 / 73.1 / 76.0 % for orders ≤ 1 / 2 / 3, rising to 83.4 % at order ≤ 10; training 77.6 %; 0.127 % of photons converted; 78.3 % on all 3,042 test images. The experiment delivers 0.54 of its gain over a random guess, (56.2 − 33.3)/(76.0 − 33.3) | `full_training_ideal.m` |
| Sec. V B | ten classes: ideal NLONN with six modes 31.6 %; lens + camera 17.3 %; amplitude-encoded camera 22.2 % | `full_training_ten_class.m` |
| Sec. V B | choice of digits 2, 4, 7: cross-validated design on a ten-class tomography, largest margin over the simulated camera behind an absorbing mask among the leading subsets (51.8 % vs 46.5 %). The ranking of all 582 subsets of 3–5 classes was done at acquisition time and is not reproduced here | `class_subset_choice.m` |
| App. A, Eq. (A1) | pixel bound 22.96 % (ten classes), 54.4 % (2, 4, 7) | `pixel_bound.m` |
| App. A | lens + camera 64 × 64 crop 40.6 %, rule from all test images 41.5 % | `lens_camera_and_fixed_filters.m` |
| App. A | lens + camera 41.3 %; best of 17 fixed filters, π plate 46.8 %; purity-ranked mask 49.9 % (43 pixels, purity 0.53–0.58, 0.87 % passing) | `full_training_cameras.m` |
| App. A | best defocus 44.3 %; brightest pixel purity 0.40 | `paper_margins.m` |
| App. A, Fig. 6 | object-plane phase layer 51.5 % (6,724 phases) | `object_plane_phase_layer.m` |
| App. A, Fig. 6 | Fourier-plane phase layer 57.7 % (59.0 % on all 3,042 test images) | `fourier_plane_phase_layer.m` |
| App. A | trained mask 53.8 % (5 pixels, 0.004 % passing) | `full_training_trained_mask.m` |
| App. B, Fig. 8 | largest-eigenvalue share median 0.894 (IQR 0.873–0.908) | `tomography_and_design.m` |
| App. B, Figs. 7, 9a | class-mean response matrices; designs at floors 0 / 0.01 predict 58.1 / 50.3 % | `tomography_and_design.m` |
| App. B | designed masks' measured/predicted class-mean rates 0.21–1.35 (median 0.80); kernel naming 4 at 0.28–0.43, the others 0.54–1.35 | `tomography_and_design.m` |
| App. D | flagged acquisitions 0/3,150, 57/4,950, 13/7,200, 0/4,000; accuracy change ≤ 0.2 pp | `reference_drift_flags.m` |

Not included: the pump-modulator lookup table and the dark-mask check of Appendix D, which are bench calibrations rather than analysis of these data. The energy estimates of Appendix C (0.26 aJ per detected photon, the pump energy per decision from a calibration of the pump power, the digital cost of the three overlaps) are arithmetic on stated values, not analysis of these data, and have no script.

## Figures

| Figure | Drawn by | Data from |
|---|---|---|
| Fig. 1 | `make_network_figure.py` | `network_figure_data.m` |
| Fig. 2 | final render, `figures/fig2_setup.png` | not data-driven |
| Fig. 3 | `make_figures.py` | `three_class_order3.m` (a), `photon_number.m` (b) |
| Fig. 4 | `make_figures.py` | `comparison_margins.m` (after `ideal_nlonn.m`), `full_training_cameras.m`, `full_training_ideal.m`, `amplitude_map_baseline.m` |
| Fig. 5 | `make_figures.py` | `accuracy_vs_mode_order.m`, `full_training_ideal.m` |
| Fig. 6 | `make_figures.py` | `object_plane_phase_layer.m`, `fourier_plane_phase_layer.m` |
| Figs. 7, 8, 9a | `make_figures.py` | `tomography_and_design.m` |
| Fig. 9b | `make_figures.py` | `full_training_ideal.m` |
| Fig. 10 | `make_figures.py` | `full_training_ideal.m` (after `photon_number.m`) |
| Fig. 11 | `make_figures.py` | `photon_number.m`; other work from `figures/other_work.csv` (published values, each with its source) |

The response matrices rebuilt here from the tomography rates differ from those computed at acquisition in the last bit, so the no-floor design in Fig. 9a stops a few iterations earlier (368 instead of 392) at the same 58.1 %. Every other figure is identical to the paper's.

## Thesis comparisons

The paper and the thesis share the full-training comparisons below. The scripts the preprint used instead (`ideal_nlonn.m`, `masked_cameras.m`, and the filter scan of `lens_camera_and_fixed_filters.m`) are kept, and their outputs in `../results/` are unchanged. The PhD thesis compares the NLONN with every model trained on all training images (Ch. 5) and, in Appendix C, on the NLONN's own training digits (like-to-like). The scripts below read MNIST and the measured test images in `data/`.

### Full-training comparisons (thesis Ch. 5 main text)

Every model fitted on all training images: for digits 2, 4 and 7 the 18,065 training images, scored on the 450 test images and on all 3,042 test images of the three digits (the all-3,042 column of Table C.3); for ten classes the 60,000 training images, scored on the 250 test images the ten-class NLONN measured and on all 10,000. Outputs in `../results/full_training/`.

| Script | Thesis | Numbers (three classes: 450 / all 3,042 test images; ten classes: 250 / all 10,000) | Outputs | Run time |
|---|---|---|---|---|
| `full_training_ideal.m` | Figs. 5.5, 5.7, 5.9, 5.10; Table C.3 | ideal NLONN by mode order: 55.14 / 59.82 %, 73.10 / 76.15 %, 75.98 / 78.30 %, 83.44 / 84.48 % for orders ≤ 1 / 2 / 3 / 10 (order 3: training 77.62 %, 0.127 % / 0.134 % of photons converted); order-3 training history; photon-number curves 75.9 → 85.7 % (450) and 78.3 → 89.1 % (all 3,042) from 1 to 100 photons, exactly 75.98 / 76.56 % and 78.30 / 79.79 % at 1 / 2 photons (with the measured curve from `../results/photon_number.csv`) | `ideal_nlonn_orders_all.csv`, `ideal_nlonn_training_all.csv`, `photon_number_all.csv` | ~5 min |
| `full_training_cameras.m` | Fig. 5.7; Table C.3 | lens + camera 41.30 / 42.16 %; best of the 17 fixed filters on the training images (Zernike π, ρ = 1) 46.76 / 47.40 %; purity-ranked mask, acceptance chosen on the training images, 49.92 / 52.27 % (43 pixels, purity 0.53–0.58, 0.87 % passing). Check: at 3,000 per class it gives the preprint's 86 pixels, 1.32 % passing, 50.03 % | `cameras_all.csv` | ~14 min |
| `full_training_trained_mask.m` | Ch. 5; Table C.3 | trained absorbing mask 53.80 / 56.74 % (5 pixels, 0.0039 % / 0.0041 % of photons passing) | `trained_mask_all.csv` | ~2.2 h (needs about 5 GB of memory) |
| `full_training_ten_class.m` | Ch. 5 (Limitations); App. C | ten classes. Ideal six-mode NLONN (order ≤ 2): 31.09 / 31.50 % at 1,000 per class (the preprint's 31.5 %, `ideal_nlonn.m`), 31.56 / 31.81 % on all 60,000 training images, 27.37 / 28.17 % on the NLONN's 200 ten-class training digits. Lens + camera: 17.34 / 18.56 % (all training images), 16.28 / 17.52 % (200 digits). Amplitude-encoding lookup (Fischbacher & Sbaiz): 21.89 / 22.59 %, 22.24 / 22.78 %, 19.57 / 20.17 % (1,000 per class, all, 200 digits) | `ten_class_all.csv` | ~2 min |
| `full_training_ten_class_orders.m` | Ch. 5 (Limitations); App. C | ideal NLONN on ten classes versus mode order (HG orders up to 0–10, 1–66 modes), trained on all 60,000 training images: 20.72 / 20.89 %, 31.56 / 31.81 %, 37.79 / 37.80 %, 44.69 / 46.11 %, 47.45 / 49.10 % for orders ≤ 1 / 2 / 3 / 4 / 10 (3 / 6 / 10 / 15 / 66 modes). Order 2 is the six-mode basis of the ten-class measurement and reproduces the six-mode row of `full_training_ten_class.m` | `ideal_nlonn_ten_class_orders_all.csv` | ~15 min |
| `full_training_margins.m` | Ch. 5; App. C | paired margins on the 450 test images, NLONN minus line, single shot / repeated trials, ± 1 standard error: amplitude-encoding lookup trained on all training images (53.49 %) +2.7 ± 2.3 / +0.4 ± 1.3 pp, fitted on the 450 themselves (54.45 %) +1.8 ± 2.4 / −0.6 ± 1.5 pp; Fourier-plane phase layer (57.72 %, from `fourier_plane_phase_layer.m`) −1.5 ± 2.4 / −3.9 ± 1.4 pp | `margins.csv` | < 1 min |

The rest of the Ch. 5 comparison comes from the paper's scripts:
- phase layers: `object_plane_phase_layer.m` (51.5 % on the 450, 53.0 % on all 3,042) and `fourier_plane_phase_layer.m` (57.7 / 59.0 %), trained on their 90/10 split of all training images; Fig. 5.8 draws their `*_layer_training.csv`;
- amplitude-encoding baseline: `amplitude_map_baseline.m`, all training images → 450 test 53.49 %, and fitted on the 450 themselves 54.45 % (the best any pixel lookup table does on these images);
- measured NLONN: `three_class_order3.m` and `photon_number.m`.

### Like-to-like comparisons on the NLONN's split (thesis Appendix C)

Every model trained on the NLONN's own 150 training digits (the library digits, 50 per class, which include all 120 tomography digits) and scored on the same 450 test images. Outputs in `../results/nlonn_split/`.

| Script | Thesis | Numbers | Outputs | Run time |
|---|---|---|---|---|
| `nlonn_split_comparison.m` | App. C (like-to-like, 150 → 450), Table C.3 | lens + camera 40.35 %; fixed filter (Zernike π, ρ = 1) 45.42 %; object-plane layer 48.44 % (30 epochs); Fourier-plane layer 55.59 % (29 epochs); purity-ranked mask 43.38 % (404 pixels, 1.26 % passing); trained mask 47.52 % (145 pixels, 0.306 % passing); ideal NLONN 71.81 %. Checks against the preprint: lens rule from all training images 41.30 %, ideal NLONN at 1,000 per class 75.65 % | `comparison.csv` | ~2 h |
| `amplitude_map_baseline.m` | App. C (like-to-like, 150 → 450; all → all 3,042), Table C.3; also Ch. 5, see above | single-photon amplitude-encoding baseline (Fischbacher & Sbaiz): 150 digits → 450 test 51.45 %; all training images → 450 test 53.49 %; fitted on the 450 54.45 %; all training images → all 3,042 test 54.31 %. Check: Eq. (A1) 22.96 % (ten classes) | `amplitude_map_baseline.csv` | < 1 min |
| `nlonn_split_ideal.m` | App. C (like-to-like, 150 → 450), Tables C.3, C.4 | ideal ten-mode NLONN (order ≤ 3) trained on the 150 digits: 71.81 % (450 test), 75.30 % (all 3,042), training 79.07 %; photon-number curve on the 450: 71.8 / 70.6 / 81.8 / 84.2 % at 1 / 2 / 10 / 100 photons (with the measured curve from `../results/photon_number.csv`) | `ideal_nlonn_150.csv`, `photon_number_150.csv` | ~1 min |
| `nlonn_split_two_photon_check.m` | App. C (like-to-like, 150 → 450) | why two photons decide worse than one for the ideal NLONN with 150-digit kernels: exact two-photon accuracy 70.68 % with class shares from the training digits, 72.93 % with shares from the test images themselves (one photon 71.81 %); no exact ties. By kernel pair: same-kernel pairs give 57.49 %; mixed pairs (2, 4), (2, 7), (4, 7) occur 10.4 / 12.4 / 9.6 % of the time; a coin flip on them gives exactly the one-photon 71.81 %, while the training shares name 2, 2 and 7, each time the less frequent true class | prints only | ~1 min |
