%% NLONN against the amplitude-encoding lookup and the Fourier-plane phase layer, paired on the 450 test images
% Per-image NLONN accuracy (single shot: the recorded class is right; repeated trials: trial accuracy) minus the
% comparator's, mean +- 1 standard error over the 450 images, as comparison_margins.m.
% Amplitude-encoding lookup as amplitude_map_baseline.m: a pixel's class has the largest mean photon probability over
% all training images of digits 2, 4, 7 (equal priors, ties to the first class), or the largest summed probability over
% the 450 test images themselves (test-set fit). Fourier-plane phase layer: per-image results of
% fourier_plane_phase_layer.m (run it and three_class_order3.m first).
% Writes ../results/full_training/margins.csv.
clear; clc;
cd(fileparts(mfilename('fullpath')));
out = fullfile('..', 'results', 'full_training'); if ~isfolder(out), mkdir(out); end
res = fullfile('..', 'results');
nl = readtable(fullfile(res, 'three_class_order3_images.csv'));
fp = readtable(fullfile(res, 'fourier_plane_layer_images.csv'));
assert(isequal(nl.mnist_index, fp.mnist_index), 'different test images');

mn = load(fullfile('..', 'data', 'mnist', 'MNIST.mat'));
test = load(fullfile('..', 'data', 'three_class_order3', 'test.mat'));
classes = double(test.classes(:))';
Xtr = reshape(double(mn.training.images), 784, []); ytr = double(mn.training.labels(:))';
Xte = reshape(double(mn.test.images), 784, []); yte = double(mn.test.labels(:))';
k_tr = ismember(ytr, classes);
Wtr = Xtr(:, k_tr) ./ sum(Xtr(:, k_tr), 1); y3 = ytr(k_tr);          % each image's photon distribution over pixels
W450 = Xte(:, nl.mnist_index) ./ sum(Xte(:, nl.mnist_index), 1); y450 = yte(nl.mnist_index);
assert(isequal(y450(:), nl.label(:)), 'labels disagree with MNIST');
score = @(d) sum(W450 .* (d(:) == y450), 1);                      % per-image probability of a correct decision

m = zeros(784, numel(classes));
for q = 1:numel(classes), m(:, q) = mean(Wtr(:, y3 == classes(q)), 2); end
[~, j] = max(m, [], 2); map_all = score(classes(j));               % trained on all training images
[~, j] = max(W450 * double(y450(:) == classes), [], 2); map_fit = score(classes(j));   % fitted on the 450

single = double(nl.single_shot_class == nl.label)';
trials = nl.trial_accuracy';
se = @(v) std(v) / sqrt(numel(v));
names = {'amplitude_map_all_training'; 'amplitude_map_fit_450'; 'fourier_plane_layer'};
lines = {map_all, map_fit, fp.fourier_plane_layer'};
T = table(names, zeros(3, 1), zeros(3, 1), zeros(3, 1), zeros(3, 1), zeros(3, 1), 'VariableNames', ...
    {'line', 'accuracy', 'single_shot_margin', 'single_shot_se', 'trials_margin', 'trials_se'});
for k = 1:3
    c = lines{k};
    T{k, 2:6} = 100 * [mean(c), mean(single - c), se(single - c), mean(trials - c), se(trials - c)];
    fprintf('%-27s %6.2f %% | NLONN - line: single shot %+5.1f +- %.1f pp, trials %+5.1f +- %.1f pp\n', names{k}, T{k, 2:6});
end
writetable(T, fullfile(out, 'margins.csv'));
