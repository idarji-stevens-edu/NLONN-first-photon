%% Phase-layer training curves on the NLONN's 150 training digits
% Repeats the stratified 5-fold cross-validation of nlonn_split_comparison.m (same seed, folds and schedule) and
% saves the fold-mean training and validation accuracy per epoch for Fig. 5.8. Writes ../results/nlonn_split/.
clear; clc;
cd(fileparts(mfilename('fullpath'))); addpath('functions');
out = fullfile('..', 'results', 'nlonn_split'); if ~isfolder(out), mkdir(out); end
t0 = tic;

mn = load(fullfile('..', 'data', 'mnist', 'MNIST.mat'));
test = load(fullfile('..', 'data', 'three_class_order3', 'test.mat'));
lib = load(fullfile('..', 'data', 'three_class_order3', 'library.mat'));
tom = load(fullfile('..', 'data', 'three_class_order3', 'tomography.mat'));
classes = double(test.classes);
ytr = double(mn.training.labels(:))';
itr = unique([double(tom.mnist_index(:))' double(lib.mnist_index(:))']);
assert(numel(itr) == 150);
X = mn.training.images; geo = signal_geometry(); N = geo.N; G = geo.G;

n_ep = 30; spe = 64; lr = 0.05;
rs = RandStream('mt19937ar', 'Seed', 1);
fold = zeros(size(itr));
for c = classes
    k = find(ytr(itr) == c); k = k(randperm(rs, numel(k))); fold(k) = mod(0:numel(k) - 1, 5) + 1;
end
plate = zeros(N); plate(geo.kr <= geo.spot_px) = pi;
layers = {'object_plane_layer', 'lens', zeros(G); 'fourier_plane_layer', 'fourier', ifftshift(plate)};
for L = 1:2
    [name, cam, m0] = layers{L, :};
    Tr = zeros(5, n_ep + 1); V = Tr;
    for f = 1:5
        [~, ~, h] = train_layer(X, itr(fold ~= f), itr(fold == f), ytr, geo, classes, cam, m0, n_ep, spe, lr);
        Tr(f, :) = h(:, 2)'; V(f, :) = h(:, 3)';
    end
    fprintf('%s: CV training by epoch   %s\n', name, mat2str(round(1000 * mean(Tr, 1)) / 10));
    fprintf('%s: CV validation by epoch %s\n', name, mat2str(round(1000 * mean(V, 1)) / 10));
    writetable(table((0:n_ep)', mean(Tr, 1)', mean(V, 1)', 'VariableNames', {'epoch', 'training', 'validation'}), ...
        fullfile(out, [name '_training_150.csv']));
end
fprintf('Done in %.1f min\n', toc(t0) / 60);

function [th, d, hist] = train_layer(X, itr, ival, ytr, geo, classes, cam, th, n_ep, spe, lr)
% As in nlonn_split_comparison.m: alternating full-batch Adam on the phases and refitting the pixel map.
    a = digit_fields(X(:, :, itr), geo); ya = ytr(itr);
    d = pixel_class_map(X, itr, ytr, th, geo, cam, classes);
    m1 = zeros(size(th)); m2 = m1; step = 0;
    hist = zeros(n_ep + 1, 3); hist(1, :) = [0, evalset(itr), evalset(ival)];
    for ep = 1:n_ep
        for s = 1:spe
            [~, gr] = phase_layer_objective(a, ya, th, d, geo, cam); step = step + 1;
            m1 = 0.9 * m1 + 0.1 * gr; m2 = 0.999 * m2 + 0.001 * gr.^2;
            th = th + lr * (m1 / (1 - 0.9^step)) ./ (sqrt(m2 / (1 - 0.999^step)) + 1e-12);
        end
        d = pixel_class_map(X, itr, ytr, th, geo, cam, classes);
        hist(ep + 1, :) = [ep, evalset(itr), evalset(ival)];
    end
    function v = evalset(ii)
        if isempty(ii), v = NaN; else, v = mean(score_images(X, ii, ytr(ii), th, d, geo, cam)); end
    end
end
