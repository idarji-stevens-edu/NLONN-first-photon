%% Single-photon amplitude-encoding baseline on the NLONN's split (Fischbacher & Sbaiz)
% The photon reaches pixel k of the raw 28 x 28 digit with probability b_k / sum(b), and a lookup table
% names the class assigned to that pixel (maximum a posteriori).
% Training -> test: each pixel goes to the class with the largest mean photon probability over the
% training images (equal priors, ties to the first class); an image scores the summed probability of the
% pixels assigned to its class. Test-set fit: sum_k max_c P(c, k) over the scored images, as pixel_bound.m.
% Writes ../results/nlonn_split/amplitude_map_baseline.csv.
clear; clc;
cd(fileparts(mfilename('fullpath')));
out = fullfile('..', 'results', 'nlonn_split'); if ~isfolder(out), mkdir(out); end
folder = fullfile('..', 'data', 'three_class_order3');
mn = load(fullfile('..', 'data', 'mnist', 'MNIST.mat'));
tom = load(fullfile(folder, 'tomography.mat'));
lib = load(fullfile(folder, 'library.mat'));
test = load(fullfile(folder, 'test.mat'));
classes = double(test.classes(:))';
Xtr = reshape(double(mn.training.images), 784, []); ytr = double(mn.training.labels(:))';
Xte = reshape(double(mn.test.images), 784, []); yte = double(mn.test.labels(:))';
Wtr = Xtr ./ sum(Xtr, 1); Wte = Xte ./ sum(Xte, 1);        % each image's photon distribution over pixels
score = @(W, y, d) sum(W .* (d(:) == y), 1);                % per-image probability of a correct decision
fit = @(W, y, c) sum(max(W * double(y(:) == c), [], 2)) / numel(y);   % sum_k max_c P(c, k)

%% Checks against Eq. (A1) and the 2, 4, 7 values of Appendix A
g10 = fit(Wte, yte, 0:9);
fprintf('Check: ten classes, test-set fit on all %d test images = %.2f %% (expected 22.96 %%)\n', numel(yte), 100 * g10);
assert(abs(g10 - 0.2296) < 5e-5);
k_tr = ismember(ytr, classes); k_te = ismember(yte, classes);
g3_fit = fit(Wte(:, k_te), yte(k_te), classes);
g3_tt = mean(score(Wte(:, k_te), yte(k_te), pixel_rule(Wtr(:, k_tr), ytr(k_tr), classes)));
fprintf('Check: digits %s, test-set fit on all %d = %.2f %% (expected 54.39 %%), training -> test = %.2f %% (expected 54.31 %%)\n', ...
    mat2str(classes), nnz(k_te), 100 * g3_fit, 100 * g3_tt);
assert(abs(100 * g3_fit - 54.39) < 0.006 && abs(100 * g3_tt - 54.31) < 0.006);

%% The NLONN's images: 150 training digits (tomography digits are among the library's) and 450 test images
assert(isequal(ytr(tom.mnist_index), double(tom.label(:))'), 'tomography labels disagree with MNIST');
assert(isequal(ytr(lib.mnist_index), double(lib.label(:))'), 'library labels disagree with MNIST');
assert(isequal(yte(test.mnist_index), double(test.label(:))'), 'test labels disagree with MNIST');
inr = unique([double(tom.mnist_index(:))' double(lib.mnist_index(:))']);
assert(numel(inr) == 150 && all(ismember(tom.mnist_index, lib.mnist_index)));
i450 = double(test.mnist_index(:))';
fprintf('Training digits: %d unique (per class %s); test images: %d (per class %s)\n', numel(inr), ...
    mat2str(arrayfun(@(c) nnz(ytr(inr) == c), classes)), numel(i450), mat2str(arrayfun(@(c) nnz(yte(i450) == c), classes)));

%% Four splits
W450 = Wte(:, i450); y450 = yte(i450); Wnn = Wtr(:, inr); ynn = ytr(inr);
W3 = Wtr(:, k_tr); y3 = ytr(k_tr); Wt3 = Wte(:, k_te); yt3 = yte(k_te);
V = {'like_to_like', 'NLONN training images (150 unique) -> 450 test', Wnn, ynn, W450, y450
     'all_to_450', 'all 2/4/7 training images -> 450 test [plotted]', W3, y3, W450, y450
     'fit_450', '450 test images as training and test (test-set fit)', W450, y450, W450, y450
     'all_to_all', 'all 2/4/7 training images -> all 3,042 test', W3, y3, Wt3, yt3};
fid = fopen(fullfile(out, 'amplitude_map_baseline.csv'), 'w');
fprintf(fid, 'variant,description,n_train,n_test,test_acc,test_se,train_acc\n');
for v = 1:size(V, 1)
    [key, desc, Wa, ya, Wb, yb] = V{v, :};
    if strcmp(key, 'fit_450')
        acc = fit(Wb, yb, classes); se = NaN; acc_tr = acc;
    else
        d = pixel_rule(Wa, ya, classes); s = score(Wb, yb, d);
        acc = mean(s); se = std(s) / sqrt(numel(s)); acc_tr = mean(score(Wa, ya, d));
    end
    fprintf('%-13s %-54s training %5d, test %4d: test %6.2f %% (on its training images %6.2f %%)\n', ...
        key, desc, numel(ya), numel(yb), 100 * acc, 100 * acc_tr);
    fprintf(fid, '%s,"%s",%d,%d,%.4f,%.4f,%.4f\n', key, desc, numel(ya), numel(yb), 100 * acc, 100 * se, 100 * acc_tr);
end
fclose(fid);

function d = pixel_rule(W, y, classes)
% Class of each pixel: largest mean photon probability over the training images of each class.
    m = zeros(size(W, 1), numel(classes));
    for q = 1:numel(classes), m(:, q) = mean(W(:, y == classes(q)), 2); end
    [~, j] = max(m, [], 2); d = classes(j);
end
