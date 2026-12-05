%% Diagnose the two-photon dip of the ideal NLONN with 150-digit kernels
% Exact expected accuracies (no sampling) for k = 1, 2 using class shares S from (a) the 150 training
% digits and (b) the 450 test images themselves (oracle), plus the share of exact ties at k = 2, and the same
% two-photon accuracies split by kernel pair.
clear; clc;
cd(fileparts(mfilename('fullpath'))); addpath('functions');
mn = load(fullfile('..', 'data', 'mnist', 'MNIST.mat'));
test = load(fullfile('..', 'data', 'three_class_order3', 'test.mat'));
lib = load(fullfile('..', 'data', 'three_class_order3', 'library.mat'));
tom = load(fullfile('..', 'data', 'three_class_order3', 'tomography.mat'));
classes = double(test.classes);
ytr = double(mn.training.labels(:))'; yte = double(mn.test.labels(:))';
idx = double(test.mnist_index(:))'; label = double(test.label(:))';
itr = unique([double(tom.mnist_index(:))' double(lib.mnist_index(:))']);
ite = class_indices(yte, classes, Inf);
pm = model_params(); Nm = pm.N; [B, midx] = crystal_kernels(pm);
sz = round(784 * 10.4e-6 / pm.pitch); pre = floor((Nm - sz) / 2);
map = zeros(Nm); map(pre + (1:sz), pre + (1:sz)) = imresize(reshape(1:784, 28, 28), [sz sz], 'nearest'); map = map(:);
g = exp(-(pm.X.^2 + pm.Y.^2) / pm.signal_w0^2); g = g(:) / norm(g(:));
Xtr = reshape(double(mn.training.images(:, :, itr)), 784, []); if max(Xtr(:)) > 1, Xtr = Xtr / 255; end
Xte = reshape(double(mn.test.images(:, :, ite)), 784, []); if max(Xte(:)) > 1, Xte = Xte / 255; end
ytr3 = ytr(itr);
[~, pos] = ismember(idx, ite);
blk = find(any(Xte > 0, 2) | any(Xtr > 0, 2))'; nb = numel(blk);
Bk = sparse(Nm^2, nb + 1);
for q = 1:nb, s = map == blk(q); Bk(s, q) = g(s) / norm(g(s)); end
s = ~ismember(map, blk); Bk(s, nb + 1) = g(s) / norm(g(s));
wb = abs(full(Bk' * g))'.^2;
st = @(Xq) [sqrt(wb(1:end-1))' .* exp(1i * pi * Xq(blk, :)); sqrt(wb(end)) * ones(1, size(Xq, 2))] ./ vecnorm([sqrt(wb(1:end-1))' .* exp(1i * pi * Xq(blk, :)); sqrt(wb(end)) * ones(1, size(Xq, 2))]);
K = full(Bk' * conj(B)) / norm(B(:, 1)); c = find(sum(midx, 2) <= 3);
Gtr = K(:, c)' * st(Xtr); Gte = K(:, c)' * st(Xte(:, pos));
V0 = complex(zeros(numel(c), 3));
for j = 1:3, a = Gtr(:, ytr3 == classes(j)); [U, ~] = eigs(a * a', 1); V0(:, j) = U; end
V = optimise_race_kernels(Gtr, ytr3, V0, 1500);
Ptr = abs(V' * Gtr).^2; Ptr = Ptr ./ sum(Ptr, 1);
Pte = abs(V' * Gte).^2; Pte = Pte ./ sum(Pte, 1);
shares = @(P, y) cell2mat(arrayfun(@(cc) mean(P(:, y == cc), 2), classes, 'UniformOutput', false));
for src = {'150 training digits', '450 test images (oracle)'; shares(Ptr, ytr3), shares(Pte, label)}
    S = src{2}; L = log(S); [~, row] = ismember(label, classes);
    a1 = 0; a2 = 0; ties = 0;
    for i = 1:numel(label)
        p = Pte(:, i);
        for j1 = 1:3
            [~, d] = max(L(j1, :)); a1 = a1 + p(j1) * (d == row(i));
            for j2 = 1:3
                l = L(j1, :) + L(j2, :); [m, d] = max(l);
                ties = ties + p(j1) * p(j2) * (sum(abs(l - m) < 1e-12) > 1);
                a2 = a2 + p(j1) * p(j2) * (d == row(i));
            end
        end
    end
    n = numel(label);
    fprintf('Shares from %s: k=1 %.2f %% | k=2 %.2f %% | exact ties at k=2 %.2f %%\n', src{1}, 100 * a1 / n, 100 * a2 / n, 100 * ties / n);
    disp('   class shares S (rows: kernel naming 2, 4, 7; columns: class 2, 4, 7):'); disp(round(S, 3));
end

%% Two photons by kernel pair (exact, test-image probabilities)
[~, row] = ismember(label, classes); n = numel(label);
Str = shares(Ptr, ytr3); Ste = shares(Pte, label);
same = sum(sum(Pte.^2 .* ((1:3)' == row), 1)) / n;       % both photons from the kernel naming the true class
fprintf('Same-kernel pairs give %.2f %% correct\n', 100 * same);
coin = 0; bayes = [0 0];
for pr = [1 2; 1 3; 2 3]'
    w = 2 * Pte(pr(1), :) .* Pte(pr(2), :);               % probability of this mixed pair, per image
    coin = coin + sum(w .* ismember(row, pr)) / 2 / n;    % coin flip between the two named classes
    [~, d1] = max(log(Str(pr(1), :)) + log(Str(pr(2), :)));
    [~, d2] = max(log(Ste(pr(1), :)) + log(Ste(pr(2), :)));
    bayes = bayes + [sum(w .* (row == d1)), sum(w .* (row == d2))] / n;
    fprintf('Pair (%d, %d): %.1f %% of pairs | true class %d %.1f %%, %d %.1f %%, other %.1f %% | decision %d (training shares), %d (test shares)\n', ...
        classes(pr(1)), classes(pr(2)), 100 * sum(w) / n, classes(pr(1)), 100 * sum(w .* (row == pr(1))) / n, ...
        classes(pr(2)), 100 * sum(w .* (row == pr(2))) / n, 100 * sum(w .* ~ismember(row, pr)) / n, classes(d1), classes(d2));
end
fprintf('Two photons, coin flip on mixed pairs: %.2f %% | Bayes, training shares %.2f %%, test shares %.2f %%\n', ...
    100 * (same + coin), 100 * (same + bayes(1)), 100 * (same + bayes(2)));
