%% Ideal NLONN on the NLONN's own split, plus the all-training-images best case
% (1) Orders 0-10 trained on the 150 NLONN training digits, scored on the 450 test images (Fig. 5.10),
%     with the order-3 training history (Fig. 5.9) and photon-number curve (Fig. 5.5).
% (2) Order 3 trained on all training images of digits 2, 4, 7 (Appendix C best case).
% Construction as in ideal_nlonn.m / nlonn_split_comparison.m. Writes ../results/nlonn_split/.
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
idx = double(test.mnist_index(:))'; label = double(test.label(:))';
itr = unique([double(tom.mnist_index(:))' double(lib.mnist_index(:))']);
assert(numel(itr) == 150);
ite = class_indices(yte, classes, Inf); iall = class_indices(ytr, classes, Inf);

pm = model_params(); Nm = pm.N;
[B, midx] = crystal_kernels(pm);
sz = round(784 * 10.4e-6 / pm.pitch); pre = floor((Nm - sz) / 2);
map = zeros(Nm); map(pre + (1:sz), pre + (1:sz)) = imresize(reshape(1:784, 28, 28), [sz sz], 'nearest'); map = map(:);
g = exp(-(pm.X.^2 + pm.Y.^2) / pm.signal_w0^2); g = g(:) / norm(g(:));
[Xte, yte3, ite3] = gray(mn.test, ite);
[~, pos] = ismember(idx, ite3); assert(all(pos > 0) && isequal(yte3(pos), label));

%% (1) 150 NLONN digits, orders 0-10
[Xtr, ytr3] = gray(mn.training, itr);
[K, st] = basis(Xtr, Xte, map, g, B, Nm);
Atr = st(Xtr); Ate = st(Xte);
ks = 0:10; n_modes = zeros(size(ks)); acc450 = n_modes; accall = n_modes; acctr = n_modes; click450 = n_modes; clickall = n_modes;
for t = 1:numel(ks)
    c = find(sum(midx, 2) <= ks(t)); n_modes(t) = numel(c);
    Gtr = K(:, c)' * Atr; Gte = K(:, c)' * Ate;
    if numel(c) == 1
        acc450(t) = 1 / 3; accall(t) = 1 / 3; acctr(t) = 1 / 3;
        clickall(t) = mean(abs(Gte).^2); click450(t) = mean(abs(Gte(pos)).^2); continue
    end
    [V, hist] = fit_kernels(Gtr, ytr3, classes);
    Pt = abs(V' * Gte).^2; pc = first_click_prob(Pt, yte3, classes);
    acctr(t) = mean(first_click_prob(abs(V' * Gtr).^2, ytr3, classes));
    acc450(t) = mean(pc(pos)); accall(t) = mean(pc);
    click450(t) = mean(sum(Pt(:, pos), 1)); clickall(t) = mean(sum(Pt, 1));
    fprintf('150 digits, order <= %2d (%2d modes): training %.2f %% | 450 test %.2f %% | all %d test %.2f %% | click %.4f %% (450)\n', ...
        ks(t), n_modes(t), 100 * acctr(t), 100 * acc450(t), numel(yte3), 100 * accall(t), 100 * click450(t));
    if ks(t) == 3
        writetable(table((0:numel(hist) - 1)', hist(:), 'VariableNames', {'step', 'training_accuracy'}), ...
            fullfile(out, 'ideal_nlonn_training_150.csv'));
        P_test = Pt(:, pos) ./ sum(Pt(:, pos), 1);
        P_train = abs(V' * Gtr).^2; P_train = P_train ./ sum(P_train, 1);
    end
end
writetable(table(ks(:), n_modes(:), 100 * acctr(:), 100 * acc450(:), 100 * accall(:), click450(:), clickall(:), ...
    'VariableNames', {'max_order', 'n_modes', 'train_acc', 'accuracy_450', 'accuracy_all', 'click_450', 'click_all'}), ...
    fullfile(out, 'ideal_nlonn_orders_150.csv'));

%% Photon-number curve of the ideal NLONN with the 150-digit kernels (as photon_number.m, seed 7)
pk = [1 2 3 4 5 7 10 15 20 30 50 70 100]; n = numel(label); n_rep = 2000;
rs = RandStream('mt19937ar', 'Seed', 7);
S = zeros(size(P_train, 1), numel(classes));
for c = 1:numel(classes), S(:, c) = mean(P_train(:, ytr3 == classes(c)), 2); end
logS = log(S);
acc_id = zeros(n, numel(pk));
for i = 1:n
    cdf = cumsum(P_test(:, i)); cdf = cdf / cdf(end);
    o = discretize(rand(rs, max(pk), n_rep), [0; cdf]);
    for q = 1:numel(pk)
        L = zeros(n_rep, numel(classes));
        for c = 1:numel(classes), L(:, c) = sum(reshape(logS(o(1:pk(q), :), c), pk(q), n_rep), 1)'; end
        [~, d] = max(L, [], 2); acc_id(i, q) = mean(classes(d) == label(i));
    end
end
M = readtable(fullfile('..', 'results', 'photon_number.csv'));
assert(isequal(M.photons(:), pk(:)));
T = table(pk(:), M.nlonn, M.nlonn_err, 100 * mean(acc_id, 1)', 100 * std(acc_id, 0, 1)' / sqrt(n), ...
    'VariableNames', {'photons', 'nlonn', 'nlonn_err', 'ideal_nlonn', 'ideal_nlonn_err'});
writetable(T, fullfile(out, 'photon_number_150.csv'));
fprintf('Ideal NLONN (150-digit kernels) by photons %s: %s\n', mat2str(pk), mat2str(round(1000 * mean(acc_id, 1)) / 10));

%% (2) Best case: order 3 trained on all training images
[Xtr, ytr3] = gray(mn.training, iall);
[K, st] = basis(Xtr, Xte, map, g, B, Nm);
c = find(sum(midx, 2) <= 3);
Gtr = K(:, c)' * st(Xtr); Gte = K(:, c)' * st(Xte);
V = fit_kernels(Gtr, ytr3, classes);
Pt = abs(V' * Gte).^2; pc = first_click_prob(Pt, yte3, classes);
fprintf('All %d training images, order <= 3: training %.2f %% | 450 test %.2f %% | all %d test %.2f %% | click %.4f %% (450), %.4f %% (all)\n', ...
    numel(iall), 100 * mean(first_click_prob(abs(V' * Gtr).^2, ytr3, classes)), 100 * mean(pc(pos)), numel(yte3), ...
    100 * mean(pc), 100 * mean(sum(Pt(:, pos), 1)), 100 * mean(sum(Pt, 1)));
fprintf('Done in %.1f min\n', toc(t0) / 60);

%% ---------------------------------------------------------------------------------------------
function [K, st] = basis(Xtr, Xte, map, g, B, Nm)
% Block basis of the lit MNIST pixels (as ideal_nlonn.m) and the projected HG kernels.
    blk = find(any(Xte > 0, 2) | any(Xtr > 0, 2))'; nb = numel(blk);
    Bk = sparse(Nm^2, nb + 1);
    for q = 1:nb, s = map == blk(q); Bk(s, q) = g(s) / norm(g(s)); end
    s = ~ismember(map, blk); Bk(s, nb + 1) = g(s) / norm(g(s));
    wb = abs(full(Bk' * g))'.^2;
    st = @(Xq) normc_([sqrt(wb(1:end-1))' .* exp(1i * pi * Xq(blk, :)); sqrt(wb(end)) * ones(1, size(Xq, 2))]);
    K = full(Bk' * conj(B)) / norm(B(:, 1));
end

function [V, hist] = fit_kernels(Gtr, y, classes)
    V0 = complex(zeros(size(Gtr, 1), numel(classes)));
    for j = 1:numel(classes), a = Gtr(:, y == classes(j)); [U, ~] = eigs(a * a', 1); V0(:, j) = U; end
    [V, hist] = optimise_race_kernels(Gtr, y, V0, 1500);
end

function [Xg, yg, ii] = gray(D, ii)
    lab = double(D.labels(:))'; Xg = reshape(double(D.images(:, :, ii)), 784, []); if max(Xg(:)) > 1, Xg = Xg / 255; end
    yg = lab(ii);
end

function A = normc_(A), A = A ./ vecnorm(A); end
