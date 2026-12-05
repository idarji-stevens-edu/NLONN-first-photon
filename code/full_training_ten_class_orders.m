%% Ideal NLONN on ten classes versus mode order, trained on all 60,000 training images
% As full_training_ideal.m part (1), for all ten MNIST classes: one kernel per class, HG modes of order <= k
% (k = 0-10, 1-66 modes), 1,500 iterations. Scored on the 250 test images measured with the ten-class NLONN
% (data/ten_class_order2/test.mat) and on all 10,000 MNIST test images. Order 2 (six modes) is the basis of the
% ten-class measurement and reproduces the ideal six-mode row of full_training_ten_class.m.
% Writes ../results/full_training/ideal_nlonn_ten_class_orders_all.csv.
clear; clc;
cd(fileparts(mfilename('fullpath'))); addpath('functions');
out = fullfile('..', 'results', 'full_training'); if ~isfolder(out), mkdir(out); end
t0 = tic;

mn = load(fullfile('..', 'data', 'mnist', 'MNIST.mat'));
test = load(fullfile('..', 'data', 'ten_class_order2', 'test.mat'));
classes = 0:9;
ytr = double(mn.training.labels(:))'; yte = double(mn.test.labels(:))';
idx = double(test.mnist_index(:))'; label = double(test.label(:))';
assert(isequal(yte(idx), label));
iall = class_indices(ytr, classes, Inf); ite = class_indices(yte, classes, Inf);
assert(numel(iall) == 60000 && numel(ite) == 10000);
[~, pos] = ismember(idx, ite); assert(all(pos > 0));
se = @(a) 100 * std(a) / sqrt(numel(a));

pm = model_params(); Nm = pm.N;
[B, midx] = crystal_kernels(pm);
sz = round(784 * 10.4e-6 / pm.pitch); pre = floor((Nm - sz) / 2);
map = zeros(Nm); map(pre + (1:sz), pre + (1:sz)) = imresize(reshape(1:784, 28, 28), [sz sz], 'nearest'); map = map(:);
g = exp(-(pm.X.^2 + pm.Y.^2) / pm.signal_w0^2); g = g(:) / norm(g(:));

[Xte, y_te] = gray(mn.test, ite);
[Xtr, y_tr] = gray(mn.training, iall);
% lit-pixel basis as ideal_nlonn.m (pixels lit in the training or test images)
blk = find(any(Xte > 0, 2) | any(Xtr > 0, 2))'; nb = numel(blk);
Bk = sparse(Nm^2, nb + 1);
for q = 1:nb, s = map == blk(q); Bk(s, q) = g(s) / norm(g(s)); end
s = ~ismember(map, blk); Bk(s, nb + 1) = g(s) / norm(g(s));
wb = abs(full(Bk' * g))'.^2;
st = @(Xq) normc_([sqrt(wb(1:end-1))' .* exp(1i * pi * Xq(blk, :)); sqrt(wb(end)) * ones(1, size(Xq, 2))]);
K = full(Bk' * conj(B)) / norm(B(:, 1));
Ate = st(Xte); clear Xte
Gall = zeros(size(K, 2), numel(iall));                       % projections onto all modes, in batches
for b = 1:5000:numel(iall), r = b:min(b + 4999, numel(iall)); Gall(:, r) = K' * st(Xtr(:, r)); end
clear Xtr

ks = 0:10; n_modes = zeros(size(ks)); acc250 = n_modes; se250 = n_modes; accall = n_modes; acctr = n_modes; click250 = n_modes; clickall = n_modes;
for t = 1:numel(ks)
    c = find(sum(midx, 2) <= ks(t)); n_modes(t) = numel(c);
    Gtr = Gall(c, :); Gte = K(:, c)' * Ate;
    if numel(c) == 1
        acc250(t) = 1 / 10; accall(t) = 1 / 10; acctr(t) = 1 / 10;
        click250(t) = mean(abs(Gte(pos)).^2); clickall(t) = mean(abs(Gte).^2); continue
    end
    V0 = complex(zeros(numel(c), numel(classes)));
    for j = 1:numel(classes), a = Gtr(:, y_tr == classes(j)); [U, ~] = eigs(a * a', 1); V0(:, j) = U; end
    V = optimise_race_kernels(Gtr, y_tr, V0, 1500);
    Pt = abs(V' * Gte).^2; pc = first_click_prob(Pt, y_te, classes);
    acctr(t) = mean(first_click_prob(abs(V' * Gtr).^2, y_tr, classes));
    acc250(t) = mean(pc(pos)); se250(t) = se(pc(pos)) / 100; accall(t) = mean(pc);
    click250(t) = mean(sum(Pt(:, pos), 1)); clickall(t) = mean(sum(Pt, 1));
    fprintf('Ten classes, all training, order <= %2d (%2d modes): training %.2f %% | 250 test %.2f +- %.2f %% | all 10000 test %.2f %% | click %.4f %% (250), %.4f %% (all) | %.1f min\n', ...
        ks(t), n_modes(t), 100 * acctr(t), 100 * acc250(t), 100 * se250(t), 100 * accall(t), 100 * click250(t), 100 * clickall(t), toc(t0) / 60);
end
writetable(table(ks(:), n_modes(:), 100 * acctr(:), 100 * acc250(:), 100 * se250(:), 100 * accall(:), click250(:), clickall(:), ...
    'VariableNames', {'max_order', 'n_modes', 'train_acc', 'accuracy_250', 'se_250', 'accuracy_all', 'click_250', 'click_all'}), ...
    fullfile(out, 'ideal_nlonn_ten_class_orders_all.csv'));
fprintf('Done in %.1f min\n', toc(t0) / 60);

%% ---------------------------------------------------------------------------------------------
function [Xg, yg] = gray(D, ii)
% Gray levels in [0, 1], as ideal_nlonn.m (MNIST.mat may hold 0-255 or 0-1).
    lab = double(D.labels(:))'; Xg = reshape(double(D.images(:, :, ii)), 784, []);
    if isinteger(D.images) || max(Xg(:)) > 1, Xg = Xg / 255; end
    yg = lab(ii);
end

function A = normc_(A), A = A ./ vecnorm(A); end
