"""Run every Python script in order: the counterpart of code/run_all.m.
Each script runs in its own Python process (as MATLAB's clear), prints the numbers it reproduces and writes its
CSV files to ../results_python/. Then check_against_matlab.py compares them with the MATLAB results in ../results/.
Usage: python run_all.py [--quick]   (--quick skips the long-running sections: the phase layers, the masked
cameras and the thesis comparisons, about 9 h of the total; the scripts that read their CSVs are skipped too)."""
import os
import subprocess
import sys
import time

os.chdir(os.path.dirname(os.path.abspath(__file__)))

SECTIONS = [
    ('Bench data (Sec. IV A, V; Appendix C)', False,
     ['three_class_order3', 'accuracy_vs_mode_order', 'ten_class_order2', 'reference_drift_flags']),
    ('Tomography and kernel design (Appendix B)', False, ['tomography_and_design']),
    ('Linear optics and cameras (Appendix A)', False, ['pixel_bound', 'lens_camera_and_fixed_filters']),
    ('Linear optics and cameras (Appendix A): long-running', True,
     ['object_plane_phase_layer', 'fourier_plane_phase_layer', 'masked_cameras']),
    ('Ideal NLONN, subset choice, Fig. 1 data', False,
     ['crystal_model', 'ideal_nlonn', 'photon_number', 'class_subset_choice', 'network_figure_data']),
    ('Comparison (after the long-running Appendix A section)', True, ['comparison_margins']),
    # Full-training comparisons (thesis Ch. 5, App. C); the trained mask needs about 5 GB of memory
    ('Full-training comparisons (thesis Ch. 5, App. C): long-running', True,
     ['full_training_ideal',                 # after photon_number, whose CSV it reads
      'full_training_cameras', 'full_training_trained_mask', 'full_training_ten_class', 'full_training_ten_class_orders',
      'full_training_margins',               # after three_class_order3 and fourier_plane_phase_layer, whose CSVs it reads
      'paper_margins']),                     # after full_training_cameras and full_training_trained_mask, whose CSVs it reads
    ('Like-to-like comparisons on the NLONN\'s split (thesis App. C)', False,
     ['amplitude_map_baseline', 'nlonn_split_two_photon_check', 'nlonn_split_ideal']),   # nlonn_split_ideal after photon_number
    ('Like-to-like comparisons on the NLONN\'s split (thesis App. C): long-running', True, ['nlonn_split_comparison']),
]

quick = '--quick' in sys.argv
t0 = time.time()
for title, slow, scripts in SECTIONS:
    if quick and slow:
        print('\n%% %s: skipped (--quick)' % title)
        continue
    print('\n%% %s' % title)
    for s in scripts:
        print('\n--- %s.py' % s, flush=True)
        subprocess.run([sys.executable, s + '.py'], check=True)
print('\n%% Check against the MATLAB results (%.0f min so far)' % ((time.time() - t0) / 60), flush=True)
subprocess.run([sys.executable, 'check_against_matlab.py'])
