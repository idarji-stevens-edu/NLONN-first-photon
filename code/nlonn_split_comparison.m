%% Like-to-like comparisons on the NLONN's own split
% Every Fig. 5.7 comparator rebuilt from the NLONN's own training digits: the 150 library digits
% (50 per class; they include all 120 tomography digits), scored on the same 450 test images.
% Writes ../results/nlonn_split/comparison.csv.
clear; clc;
cd(fileparts(mfilename('fullpath'))); addpath('functions');
out = fullfile('..', 'results', 'nlonn_split'); if ~isfolder(out), mkdir(out); end
t0 = tic;

mn = load(fullfile('..', 'data', 'mnist', 'MNIST.mat'));
test = load(fullfile('..', 'data', 'three_class_order3', 'test.mat'));
lib = load(fullfile('..', 'data', 'three_class_order3', 'library.mat'));
tom = load(fullfile('..', 'data', 'three_class_order3', 'tomography.mat'));
classes = double(test.classes);
ytr = double(mn.training.labels(:))'; yte = double(mn.test.labels(:))';
idx = double(test.mnist_index(:))'; y = double(test.label(:))';
assert(isequal(yte(idx), y), 'test labels disagree with MNIST');
itr = unique([double(tom.mnist_index(:))' double(lib.mnist_index(:))']);
assert(isequal(ytr(double(lib.mnist_index(:))'), double(lib.label(:))'), 'library labels disagree with MNIST');
assert(numel(itr) == 150 && all(ismember(double(tom.mnist_index), lib.mnist_index)));
fprintf('NLONN training digits: %d unique (per class %s); test images: %d\n', numel(itr), ...
    mat2str(arrayfun(@(c) nnz(ytr(itr) == c), classes)), numel(idx));
X = mn.training.images; geo = signal_geometry(); N = geo.N; G = geo.G;
R = {};   % rows: line, training accuracy, test accuracy (450), note

%% Lens + Fourier-plane camera
d = pixel_class_map(X, itr, ytr, zeros(G), geo, 'lens', classes);
a_tr = mean(score_images(X, itr, ytr(itr), zeros(G), d, geo, 'lens'));
a_te = mean(score_images(mn.test.images, idx, y, zeros(G), d, geo, 'lens'));
fprintf('Lens + camera: training %.2f %% | test %.2f %%\n', 100 * a_tr, 100 * a_te);
R(end+1, :) = {'lens', a_tr, a_te, 'pixel rule from the 150 digits'};
iall = class_indices(ytr, classes, Inf);
d_all = pixel_class_map(X, iall, ytr, zeros(G), geo, 'lens', classes);
fprintf('   check, rule from all %d training images: %.2f %% (reported 41.3 %%)\n', numel(iall), ...
    100 * mean(score_images(mn.test.images, idx, y, zeros(G), d_all, geo, 'lens')));

%% Seventeen fixed phase filters, chosen on the 150 digits
kind = {}; a = []; b = [];
for beta = [0.25 0.5 1 2 4], kind{end+1} = 'defocus'; a(end+1) = beta; b(end+1) = 0; end %#ok<SAGROW>
for rho = [0.5 1 2 4], for phi = [pi/2 -pi/2 pi], kind{end+1} = 'zernike'; a(end+1) = phi; b(end+1) = rho; end, end %#ok<SAGROW>
acc_train = zeros(1, 17); acc_test = zeros(1, 17);
for s = 1:17
    [mask, cam] = fixed_filter(kind{s}, a(s), b(s), geo);
    ds = pixel_class_map(X, itr, ytr, mask, geo, cam, classes);
    acc_train(s) = mean(score_images(X, itr, ytr(itr), mask, ds, geo, cam));
    acc_test(s) = mean(score_images(mn.test.images, idx, y, mask, ds, geo, cam));
end
[~, best] = max(acc_train);
fprintf('Fixed filter chosen on the 150 digits: %s %.2f, %.1f: training %.2f %% | test %.2f %%\n', kind{best}, ...
    a(best) / pi^strcmp(kind{best}, 'zernike'), b(best), 100 * acc_train(best), 100 * acc_test(best));
R(end+1, :) = {'fixed_filter', acc_train(best), acc_test(best), sprintf('%s %.2f, %.1f chosen on the 150 digits', ...
    kind{best}, a(best) / pi^strcmp(kind{best}, 'zernike'), b(best))};

%% Trained phase layers: original schedule (30 epochs x 64 Adam steps, lr 0.05, map refit each epoch),
% full-batch steps on the training digits; epoch count chosen by stratified 5-fold cross-validation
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
    V = zeros(5, n_ep + 1);
    for f = 1:5
        [~, ~, h] = train_layer(X, itr(fold ~= f), itr(fold == f), ytr, geo, classes, cam, m0, n_ep, spe, lr);
        V(f, :) = h(:, 3)';
    end
    [~, k] = max(mean(V, 1)); e_best = k - 1;
    [th, d, h] = train_layer(X, itr, [], ytr, geo, classes, cam, m0, e_best, spe, lr);
    a_te = mean(score_images(mn.test.images, idx, y, th, d, geo, cam));
    fprintf('%s: CV validation by epoch %s\n', name, mat2str(round(1000 * mean(V, 1)) / 10));
    fprintf('%s: %d epochs (CV): training %.2f %% | test %.2f %%\n', name, e_best, 100 * h(end, 2), 100 * a_te);
    R(end+1, :) = {name, h(end, 2), a_te, sprintf('%d epochs chosen by 5-fold CV', e_best)}; %#ok<SAGROW>
    [th30, d30, h30] = train_layer(X, itr, [], ytr, geo, classes, cam, m0, n_ep, spe, lr);
    a30 = mean(score_images(mn.test.images, idx, y, th30, d30, geo, cam));
    fprintf('   %s without early stopping (30 epochs): training %.2f %% | test %.2f %%\n', name, 100 * h30(end, 2), 100 * a30);
    R(end+1, :) = {[name '_30ep'], h30(end, 2), a30, 'all 30 epochs, no early stopping'}; %#ok<SAGROW>
end

%% Absorbing masks (Fourier-plane camera), rules from the 150 digits
Ztr = centred(camera_distributions(digit_fields(X(:, :, itr), geo), zeros(G), geo, 'lens'), N);
Zte = centred(camera_distributions(digit_fields(mn.test.images(:, :, idx), geo), zeros(G), geo, 'lens'), N);
ite = class_indices(yte, classes, Inf); iout = ite(~ismember(ite, idx));
Zout = centred(camera_distributions(digit_fields(mn.test.images(:, :, iout), geo), zeros(G), geo, 'lens'), N);
targets = logspace(-3, 0, 31);
[A, n_pix] = masked_camera_purity(single(Ztr), ytr(itr), Zte, y, targets);
A_out = masked_camera_purity(single(Ztr), ytr(itr), Zout, yte(iout), targets);
[~, k] = max(mean(A_out, 2));
order = sort_purity(double(single(Ztr)), ytr(itr)); keep = order(1:n_pix(k));
pass = mean(sum(Zte(keep, :), 1));
fprintf('Purity-ranked mask: %d pixels, %.2f %% acceptance: test %.2f %%\n', n_pix(k), 100 * pass, 100 * mean(A(k, :)));
R(end+1, :) = {'purity_mask', NaN, mean(A(k, :)), sprintf('%d pixels, %.2f %% mean acceptance', n_pix(k), 100 * pass)};
[w, dm] = masked_camera_trained(double(Ztr), ytr(itr));
dm(isnan(dm)) = -1; p = sum(w .* Zte, 1);
at = sum(w .* Zte .* (dm(:) == y), 1) ./ max(p, realmin); at(p <= 0) = 0;
fprintf('Trained mask: %d pixels, %.4f %% acceptance: test %.2f %%\n', nnz(w > 0), 100 * mean(p), 100 * mean(at));
R(end+1, :) = {'trained_mask', NaN, mean(at), sprintf('%d pixels, %.4f %% mean acceptance', nnz(w > 0), 100 * mean(p))};

%% Ideal NLONN (ten modes, order <= 3), trained on the 150 digits; check with 1000 per class
pm = model_params(); Nm = pm.N;
[B, midx] = crystal_kernels(pm);
sz = round(784 * 10.4e-6 / pm.pitch); pre = floor((Nm - sz) / 2);
map = zeros(Nm); map(pre + (1:sz), pre + (1:sz)) = imresize(reshape(1:784, 28, 28), [sz sz], 'nearest'); map = map(:);
g = exp(-(pm.X.^2 + pm.Y.^2) / pm.signal_w0^2); g = g(:) / norm(g(:));
[Xte, yte3, ite3] = gray(mn.test, ite);
i1000 = class_indices(ytr, classes, 1000);
for run = {itr, i1000; '150 NLONN digits', '1000 per class (check, reported 75.6 %)'}
    [Xtr, ytr3] = gray(mn.training, run{1});
    blk = find(any(Xte > 0, 2) | any(Xtr > 0, 2))'; nb = numel(blk);
    Bk = sparse(Nm^2, nb + 1);
    for q = 1:nb, s = map == blk(q); Bk(s, q) = g(s) / norm(g(s)); end
    s = ~ismember(map, blk); Bk(s, nb + 1) = g(s) / norm(g(s));
    wb = abs(full(Bk' * g))'.^2;
    st = @(Xq) normc_([sqrt(wb(1:end-1))' .* exp(1i * pi * Xq(blk, :)); sqrt(wb(end)) * ones(1, size(Xq, 2))]);
    K = full(Bk' * conj(B)) / norm(B(:, 1));
    c = find(sum(midx, 2) <= 3);
    Gtr = K(:, c)' * st(Xtr); Gte = K(:, c)' * st(Xte);
    V0 = complex(zeros(numel(c), numel(classes)));
    for j = 1:numel(classes), aa = Gtr(:, ytr3 == classes(j)); [U, ~] = eigs(aa * aa', 1); V0(:, j) = U; end
    Vk = optimise_race_kernels(Gtr, ytr3, V0, 1500);
    ptr = first_click_prob(abs(Vk' * Gtr).^2, ytr3, classes);
    pc = first_click_prob(abs(Vk' * Gte).^2, yte3, classes);
    [~, pos] = ismember(idx, ite3);
    fprintf('Ideal NLONN, %s: training %.2f %% | 450 test %.2f %% | all %d test %.2f %%\n', run{2}, ...
        100 * mean(ptr), 100 * mean(pc(pos)), numel(yte3), 100 * mean(pc));
    if numel(run{1}) == 150, R(end+1, :) = {'ideal_nlonn', mean(ptr), mean(pc(pos)), 'ten modes, trained on the 150 digits'}; end %#ok<SAGROW>
end

T = cell2table(R, 'VariableNames', {'line', 'train_acc', 'test_acc', 'note'});
T.train_acc = 100 * T.train_acc; T.test_acc = 100 * T.test_acc;
writetable(T, fullfile(out, 'comparison.csv'));
fprintf('Done in %.1f min\n', toc(t0) / 60);

%% ---------------------------------------------------------------------------------------------
function [mask, cam] = fixed_filter(kind, a, b, geo)
    if strcmp(kind, 'defocus')
        mask = a * pi * geo.r2w; cam = 'lens';
    else
        plate = zeros(geo.N); plate(geo.kr <= b * geo.spot_px) = a; mask = ifftshift(plate); cam = 'fourier';
    end
end

function [th, d, hist] = train_layer(X, itr, ival, ytr, geo, classes, cam, th, n_ep, spe, lr)
% Alternating Adam on the phases (full batch of the training digits) and refitting the pixel map.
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

function Z = centred(P, N), Z = reshape(fftshift(fftshift(reshape(P, N, N, []), 1), 2), N^2, []); end

function order = sort_purity(Z, y)
    Pj = zeros(size(Z, 1), 10); for c = 0:9, Pj(:, c + 1) = sum(Z(:, y == c), 2) / numel(y); end
    [~, order] = sort(max(Pj, [], 2) ./ max(sum(Pj, 2), realmin), 'descend');
end

function [Xg, yg, ii] = gray(D, ii)
    lab = double(D.labels(:))'; Xg = reshape(double(D.images(:, :, ii)), 784, []); if max(Xg(:)) > 1, Xg = Xg / 255; end
    yg = lab(ii);
end

function A = normc_(A), A = A ./ vecnorm(A); end
