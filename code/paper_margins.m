%% The paper's remaining full-training numbers (Sec. IV B; Appendices A, C)
% Numbers of the models trained on all 18,065 training images that the full_training_*.m scripts do not print:
%   (1) the NLONN's margins over the fixed pi filter, paired on the 450 test images, +- 1 standard error, and over
%       the two masked cameras (difference of the mean accuracies);
%   (2) the best defocus of the fixed-filter scan on the 450 test images;
%   (3) the purity of the camera's brightest pixel;
%   (4) the ideal NLONN's exact kernel probabilities classified by their 15 nearest training digits.
% Reads the CSV files of three_class_order3.m, full_training_cameras.m and full_training_trained_mask.m.
% Prints only. Takes a few minutes.
clear; clc;
cd(fileparts(mfilename('fullpath'))); addpath('functions');
res = fullfile('..', 'results');
mn = load(fullfile('..', 'data', 'mnist', 'MNIST.mat'));
test = load(fullfile('..', 'data', 'three_class_order3', 'test.mat'));
classes = double(test.classes(:))';
ytr = double(mn.training.labels(:))'; idx = double(test.mnist_index(:))'; y = double(test.label(:))';
iall = class_indices(ytr, classes, Inf); assert(numel(iall) == 18065);
geo = signal_geometry(); N = geo.N;

%% (1) Margins
nl = readtable(fullfile(res, 'three_class_order3_images.csv'));
assert(isequal(nl.mnist_index(:), idx(:)), 'different test images');
single = double(nl.single_shot_class == nl.label)'; trials = nl.trial_accuracy';
se = @(v) std(v) / sqrt(numel(v));
plate = zeros(N); plate(geo.kr <= geo.spot_px) = pi; plate = ifftshift(plate);   % the filter full_training_cameras.m chooses
d = pixel_class_map(mn.training.images, iall, ytr, plate, geo, 'fourier', classes);
a = score_images(mn.test.images, idx, y, plate, d, geo, 'fourier'); a = a(:)';
fprintf('Fixed pi filter %.2f %% | NLONN - filter: single shot %+.1f +- %.1f pp, trials %+.1f +- %.1f pp\n', ...
    100 * mean(a), 100 * mean(single - a), 100 * se(single - a), 100 * mean(trials - a), 100 * se(trials - a));
cam = readtable(fullfile(res, 'full_training', 'cameras_all.csv'), 'TextType', 'string', 'Delimiter', ',');
tm = readtable(fullfile(res, 'full_training', 'trained_mask_all.csv'));
masked = [cam.accuracy_450(cam.line == "purity_mask"), tm.accuracy_450];
fprintf('Masked cameras %.1f / %.1f %% | NLONN - camera, single shot: %+.1f / %+.1f pp\n', masked, 100 * mean(single) - masked);

%% (2) Best defocus, chosen on the training images
betas = [0.25 0.5 1 2 4]; tr = zeros(1, 5); te = tr;
for s = 1:5
    m = betas(s) * pi * geo.r2w;
    [d, Ss] = pixel_class_map(mn.training.images, iall, ytr, m, geo, 'lens', classes);
    [~, q] = ismember(d, classes);
    tr(s) = sum(Ss((1:N^2)' + N^2 * (q(:) - 1))) / numel(iall);
    te(s) = mean(score_images(mn.test.images, idx, y, m, d, geo, 'lens'));
end
[~, s] = max(tr);
fprintf('Best defocus on training: beta = %.2f: %.1f %%\n', betas(s), 100 * te(s));

%% (3) Brightest pixel: share of its training photons from its most common class
S = zeros(N^2, numel(classes));
for s = 1:1000:numel(iall)
    ii = iall(s:min(s + 999, numel(iall)));
    P = camera_distributions(digit_fields(mn.training.images(:, :, ii), geo), zeros(geo.G), geo, 'lens');
    P = reshape(P, N^2, []);
    for c = 1:numel(classes), S(:, c) = S(:, c) + sum(double(P(:, ytr(ii) == classes(c))), 2); end
end
[~, k] = max(sum(S, 2));
fprintf('Brightest pixel (centre of the focal spot): purity %.2f\n', max(S(k, :)) / sum(S(k, :)));

%% (4) Ceiling of three outcomes, ideal NLONN (as photon_number.m, trained on all training images)
[P_test, P_train, y_train] = ideal_kernel_probs(mn, classes, test.mnist_index, 3, Inf);
p = predict(fitcknn(P_train', y_train(:), 'NumNeighbors', 15), P_test');
fprintf('Ideal NLONN, exact kernel probabilities: first click %.2f %%, 15 nearest training digits %.1f %%\n', ...
    100 * mean(first_click_prob(P_test, y, classes)), 100 * mean(p(:) == y(:)));
