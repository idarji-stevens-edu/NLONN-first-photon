%% Ten-class comparisons trained on all training images
% Scored on the 250 test images measured with the ten-class NLONN (data/ten_class_order2/test.mat) and on
% all 10,000 MNIST test images:
%   (1) ideal six-mode NLONN (HG modes of order <= 2), as ideal_nlonn.m task 2, with the training set varied:
%       1,000 per class (check against ideal_nlonn.m), all 60,000 training images, and the NLONN's own
%       ten-class training digits (tomography and library sets);
%   (2) lens + Fourier-plane camera, equal-prior pixel rule from all training images
%       and from the NLONN's ten-class training digits;
%   (3) amplitude-encoded MAP lookup of Fischbacher & Sbaiz (photon at pixel k with probability b_k / sum b),
%       equal-prior class-mean rule, ties to the first class, with the same training sets.
% Training images are processed in batches. Writes ../results/full_training/ten_class_all.csv.
clear; clc;
cd(fileparts(mfilename('fullpath'))); addpath('functions');
out = fullfile('..', 'results', 'full_training'); if ~isfolder(out), mkdir(out); end
t0 = tic;
mn = load(fullfile('..', 'data', 'mnist', 'MNIST.mat'));
folder = fullfile('..', 'data', 'ten_class_order2');
test = load(fullfile(folder, 'test.mat')); tom = load(fullfile(folder, 'tomography.mat')); lib = load(fullfile(folder, 'library.mat'));
classes = 0:9;
ytr = double(mn.training.labels(:))'; yte = double(mn.test.labels(:))';
idx = double(test.mnist_index(:))'; label = double(test.label(:))';
assert(isequal(yte(idx), label));
iall = class_indices(ytr, classes, Inf); i1000 = class_indices(ytr, classes, 1000);
inl = unique([double(tom.mnist_index(:))' double(lib.mnist_index(:))']);
ite = class_indices(yte, classes, Inf); [~, pos] = ismember(idx, ite); assert(all(pos > 0));
fprintf('%d test images measured; NLONN ten-class training digits: %d unique; all training images: %d\n', numel(idx), numel(inl), numel(iall));
res = {};
se = @(a) 100 * std(a) / sqrt(numel(a));

%% (1) Ideal six-mode NLONN
pm = model_params(); Nm = pm.N;
[B, midx] = crystal_kernels(pm);
sz = round(784 * 10.4e-6 / pm.pitch); pre = floor((Nm - sz) / 2);
map = zeros(Nm); map(pre + (1:sz), pre + (1:sz)) = imresize(reshape(1:784, 28, 28), [sz sz], 'nearest'); map = map(:);
g = exp(-(pm.X.^2 + pm.Y.^2) / pm.signal_w0^2); g = g(:) / norm(g(:));
c = find(sum(midx, 2) <= 2); assert(numel(c) == 6);
Xte = gray(mn.test.images, ite);
sets = {'1000 per class', i1000; 'all training images', iall; 'NLONN ten-class training digits', inl};
for q = 1:size(sets, 1)
    ii = sets{q, 2};
    % lit-pixel basis as ideal_nlonn.m (pixels lit in this training set or the test set)
    lit = any(Xte > 0, 2);
    for s = 1:5000:numel(ii), lit = lit | any(gray(mn.training.images, ii(s:min(s + 4999, end))) > 0, 2); end
    blk = find(lit)'; nb = numel(blk);
    Bk = sparse(Nm^2, nb + 1);
    for k = 1:nb, sk = map == blk(k); Bk(sk, k) = g(sk) / norm(g(sk)); end
    sk = ~ismember(map, blk); Bk(sk, nb + 1) = g(sk) / norm(g(sk));
    wb = abs(full(Bk' * g))'.^2;
    st = @(Xq) normc_([sqrt(wb(1:end-1))' .* exp(1i * pi * Xq(blk, :)); sqrt(wb(end)) * ones(1, size(Xq, 2))]);
    K = full(Bk' * conj(B)) / norm(B(:, 1)); Kc = K(:, c)';
    Gtr = zeros(numel(c), numel(ii));
    for s = 1:5000:numel(ii), r = s:min(s + 4999, numel(ii)); Gtr(:, r) = Kc * st(gray(mn.training.images, ii(r))); end
    Gte = Kc * st(Xte); y_tr = ytr(ii);
    V0 = complex(zeros(numel(c), numel(classes)));
    for j = 1:numel(classes), a = Gtr(:, y_tr == classes(j)); [U, ~] = eigs(a * a', 1); V0(:, j) = U; end
    V = optimise_race_kernels(Gtr, y_tr, V0, 1500);
    Pt = abs(V' * Gte).^2; pc = first_click_prob(Pt, yte(ite), classes);
    acc_tr = mean(first_click_prob(abs(V' * Gtr).^2, y_tr, classes));
    fprintf('Ideal six-mode NLONN, trained on %s (%d): training %.2f %% | 250 test %.2f +- %.2f %% | all %d test %.2f %%\n', ...
        sets{q, 1}, numel(ii), 100 * acc_tr, 100 * mean(pc(pos)), se(pc(pos)), numel(ite), 100 * mean(pc));
    res(end + 1, :) = {'ideal_nlonn_six_mode', sets{q, 1}, numel(ii), 100 * mean(pc(pos)), se(pc(pos)), 100 * mean(pc)};
end

%% (2) Lens + Fourier-plane camera, rule from all training images
geo = signal_geometry();
for q = 2:3
    d = pixel_class_map(mn.training.images, sets{q, 2}, ytr, zeros(geo.G), geo, 'lens', classes);
    a = score_images(mn.test.images, ite, yte(ite), zeros(geo.G), d, geo, 'lens');
    fprintf('Lens + camera, rule from %s: 250 test %.2f +- %.2f %% | all test %.2f %%\n', sets{q, 1}, 100 * mean(a(pos)), se(a(pos)), 100 * mean(a));
    res(end + 1, :) = {'lens', sets{q, 1}, numel(sets{q, 2}), 100 * mean(a(pos)), se(a(pos)), 100 * mean(a)};
end

%% (3) Amplitude-encoded MAP lookup (Fischbacher & Sbaiz)
W = @(Xq) Xq ./ sum(Xq, 1);                                   % photon distribution of each image
Pte = W(Xte); y_te = yte(ite);
for q = 1:size(sets, 1)
    ii = sets{q, 2}; M = zeros(784, numel(classes)); n = zeros(1, numel(classes));
    for s = 1:5000:numel(ii)
        r = ii(s:min(s + 4999, end)); Pr = W(gray(mn.training.images, r));
        for j = 1:numel(classes), M(:, j) = M(:, j) + sum(Pr(:, ytr(r) == classes(j)), 2); n(j) = n(j) + nnz(ytr(r) == classes(j)); end
    end
    [~, k] = max(M ./ n, [], 2);                               % equal priors; ties to the first class
    A = sum(Pte .* (classes(k)' == y_te), 1);
    fprintf('Amplitude MAP lookup, trained on %s: 250 test %.2f +- %.2f %% | all test %.2f %%\n', sets{q, 1}, 100 * mean(A(pos)), se(A(pos)), 100 * mean(A));
    res(end + 1, :) = {'amplitude_map', sets{q, 1}, numel(ii), 100 * mean(A(pos)), se(A(pos)), 100 * mean(A)};
end

writetable(cell2table(res, 'VariableNames', {'model', 'training_set', 'n_train', 'accuracy_250', 'se_250', 'accuracy_all'}), ...
    fullfile(out, 'ten_class_all.csv'));
fprintf('Done in %.1f min\n', toc(t0) / 60);

%% ---------------------------------------------------------------------------------------------
function X = gray(I, ii)
% Gray levels in [0, 1], as ideal_nlonn.m (MNIST.mat may hold 0-255 or 0-1).
    X = reshape(double(I(:, :, ii)), 784, []);
    if isinteger(I) || max(I(:, :, 1), [], 'all') > 1, X = X / 255; end
end

function A = normc_(A), A = A ./ vecnorm(A); end
