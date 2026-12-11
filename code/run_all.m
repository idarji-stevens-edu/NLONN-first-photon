%% Run every analysis script in order (about 2.5 h; most of it the two phase layers and the trained mask)
% Each script prints the numbers it reproduces and writes its CSV files to ../results.
cd(fileparts(mfilename('fullpath')));      % each script also clears the workspace

%% Bench data (Sec. IV A, V; Appendix C)
run('three_class_order3.m');
run('accuracy_vs_mode_order.m');
run('ten_class_order2.m');
run('reference_drift_flags.m');

%% Tomography and kernel design (Appendix B)
run('tomography_and_design.m');

%% Linear optics and cameras (Appendix A)
run('pixel_bound.m');
run('lens_camera_and_fixed_filters.m');
run('object_plane_phase_layer.m');
run('fourier_plane_phase_layer.m');
run('masked_cameras.m');

%% Ideal NLONN, comparison, subset choice, Fig. 1 data
run('crystal_model.m');
run('ideal_nlonn.m');
run('photon_number.m');
run('comparison_margins.m');
run('class_subset_choice.m');
run('network_figure_data.m');

%% Full-training comparisons (paper; thesis Ch. 5, App. C): long-running, about 3 h; the trained mask needs about 5 GB of memory
% Every model fitted on all training images (digits 2, 4, 7, and ten classes); writes ../results/full_training/.
run('full_training_ideal.m');                % after photon_number.m, whose CSV it reads
run('full_training_cameras.m');
run('full_training_trained_mask.m');
run('full_training_ten_class.m');
run('full_training_ten_class_orders.m');
run('full_training_margins.m');              % after three_class_order3.m and fourier_plane_phase_layer.m, whose CSVs it reads
run('paper_margins.m');                      % after full_training_cameras.m and full_training_trained_mask.m, whose CSVs it reads

%% Like-to-like comparisons on the NLONN's split (thesis App. C): long-running, about 2 h more
% Every model trained on the NLONN's 150 training digits and scored on the 450 test images; writes ../results/nlonn_split/.
run('amplitude_map_baseline.m');
run('nlonn_split_two_photon_check.m');
run('nlonn_split_ideal.m');                  % after photon_number.m, whose CSV it reads
run('nlonn_split_comparison.m');             % last: its loop variable 'run' hides MATLAB's run
