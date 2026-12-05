%% Lens camera, fixed phase plate and purity-ranked mask trained on all training images
% As lens_camera_and_fixed_filters.m and masked_cameras.m, with every rule fitted on all 18,065 training
% images of digits 2, 4, 7 (the preprint chose the plate and the masks on 3,000 per class), and each
% model scored on the 450 test images and on all 3,042 test images of the three digits.
% The purity mask's acceptance is chosen on the training images; the preprint's choice on the other
% test images is also printed. Photon distributions are accumulated in batches, so the full training
% set never sits in memory. Writes ../results/full_training/cameras_all.csv.
clear; clc;
cd(fileparts(mfilename('fullpath'))); addpath('functions');
out = fullfile('..', 'results', 'full_training'); if ~isfolder(out), mkdir(out); end
t0 = tic;
mn = load(fullfile('..', 'data', 'mnist', 'MNIST.mat'));
test = load(fullfile('..', 'data', 'three_class_order3', 'test.mat'));
classes = double(test.classes);
ytr = double(mn.training.labels(:))'; yte = double(mn.test.labels(:))';
idx = double(test.mnist_index(:))'; y = double(test.label(:))';
geo = signal_geometry(); N = geo.N;
iall = class_indices(ytr, classes, Inf); ite = class_indices(yte, classes, Inf);
[~, pos] = ismember(idx, ite); assert(numel(iall) == 18065 && all(pos > 0));
res = {};

%% Lens + Fourier-plane camera
d = pixel_class_map(mn.training.images, iall, ytr, zeros(geo.G), geo, 'lens', classes);
a = score_images(mn.test.images, ite, yte(ite), zeros(geo.G), d, geo, 'lens');
fprintf('Lens + camera: 450 test %.2f %% | all %d test %.2f %%\n', 100 * mean(a(pos)), numel(ite), 100 * mean(a));
res(end + 1, :) = {'lens', 100 * mean(a(pos)), 100 * mean(a), 'rule from all training images'};

%% Seventeen fixed phase filters, chosen by training accuracy on all training images
kind = {}; pa = []; pb = [];
for beta = [0.25 0.5 1 2 4], kind{end+1} = 'defocus'; pa(end+1) = beta; pb(end+1) = 0; end
for rho = [0.5 1 2 4], for phi = [pi/2 -pi/2 pi], kind{end+1} = 'zernike'; pa(end+1) = phi; pb(end+1) = rho; end, end
acc_train = zeros(1, 17); masks = cell(1, 17); cams = cell(1, 17); maps = cell(1, 17);
for s = 1:17
    if strcmp(kind{s}, 'defocus'), masks{s} = pa(s) * pi * geo.r2w; cams{s} = 'lens';
    else, plate = zeros(N); plate(geo.kr <= pb(s) * geo.spot_px) = pa(s); masks{s} = ifftshift(plate); cams{s} = 'fourier'; end
    [maps{s}, Ss] = pixel_class_map(mn.training.images, iall, ytr, masks{s}, geo, cams{s}, classes);
    [~, q] = ismember(maps{s}, classes);
    acc_train(s) = sum(Ss((1:N^2)' + N^2 * (q(:) - 1))) / numel(iall);
    fprintf('   %-8s %5.2f, %3.1f: training %.2f %%\n', kind{s}, pa(s) / pi^strcmp(kind{s}, 'zernike'), pb(s), 100 * acc_train(s));
end
[~, best] = max(acc_train);
a = score_images(mn.test.images, ite, yte(ite), masks{best}, maps{best}, geo, cams{best});
note = sprintf('%s %.2f (phi/pi), %.1f (rho)', kind{best}, pa(best) / pi^strcmp(kind{best}, 'zernike'), pb(best));
fprintf('Best fixed filter on training: %s: 450 test %.2f %% | all test %.2f %%\n', note, 100 * mean(a(pos)), 100 * mean(a));
res(end + 1, :) = {'fixed_filter', 100 * mean(a(pos)), 100 * mean(a), note};

%% Purity-ranked mask: check against the preprint at 3,000 per class, then all training images
targets = logspace(-3, 0, 31);
Zte = cam(mn.test.images, ite, geo);                        % all 3,042 test images, centred pixel order
iout = setdiff(1:numel(ite), pos);                          % test images outside the 450
for setting = 1:2
    if setting == 1, itr = class_indices(ytr, classes, 3000); else, itr = iall; end
    [A450, Aall, Aout, Atr, n_pix, pur, accept] = purity_mask(mn.training.images, itr, ytr(itr), Zte, yte(ite), pos, iout, targets, geo);
    [~, kt] = max(Atr); [~, ko] = max(Aout);
    fprintf('Purity mask, %d training images: acceptance chosen on training: %d pixels (purity %.2f-%.2f), %.2f %% passing, 450 test %.2f %%, all test %.2f %%\n', ...
        numel(itr), n_pix(kt), pur(kt, 1), pur(kt, 2), 100 * accept(kt), 100 * A450(kt), 100 * Aall(kt));
    fprintf('    acceptance chosen on the other test images (preprint): %d pixels (purity %.2f-%.2f), %.2f %% passing, 450 test %.2f %%\n', ...
        n_pix(ko), pur(ko, 1), pur(ko, 2), 100 * accept(ko), 100 * A450(ko));
    if setting == 2
        res(end + 1, :) = {'purity_mask', 100 * A450(kt), 100 * Aall(kt), sprintf('%d pixels, purity %.2f-%.2f, %.2f %% passing (450), acceptance chosen on training', ...
            n_pix(kt), pur(kt, 1), pur(kt, 2), 100 * accept(kt))};
    end
end
writetable(cell2table(res, 'VariableNames', {'line', 'accuracy_450', 'accuracy_all', 'note'}), fullfile(out, 'cameras_all.csv'));
fprintf('Done in %.1f min\n', toc(t0) / 60);

%% ---------------------------------------------------------------------------------------------
function Z = cam(X, ii, geo)
% Fourier-plane photon distributions (pixels x images, centred order), as masked_cameras.m.
    N = geo.N; Z = zeros(N^2, numel(ii), 'single');
    for s = 1:1000:numel(ii)
        q = s:min(s + 999, numel(ii));
        P = camera_distributions(digit_fields(X(:, :, ii(q)), geo), zeros(geo.G), geo, 'lens');
        Z(:, q) = single(reshape(fftshift(fftshift(reshape(P, N, N, []), 1), 2), N^2, []));
    end
end

function [A450, Aall, Aout, Atr, n_pix, pur, accept] = purity_mask(X, itr, ytr, Zte, yte, pos, iout, targets, geo)
% Same rule as masked_camera_purity.m, accumulated over batches of training images.
    nt = numel(targets); n_tr = numel(itr); classes = unique(ytr);
    Pj = zeros(geo.N^2, numel(classes));
    for s = 1:1000:n_tr
        q = s:min(s + 999, n_tr); Z = double(cam(X, itr(q), geo));
        for c = 1:numel(classes), Pj(:, c) = Pj(:, c) + sum(Z(:, ytr(q) == classes(c)), 2); end
    end
    Pj = Pj / n_tr; Px = sum(Pj, 2);
    purity = max(Pj, [], 2) ./ max(Px, realmin);
    [~, order] = sort(purity, 'descend'); acc_cum = cumsum(Px(order));
    keep = cell(nt, 1); n_pix = zeros(nt, 1); pur = zeros(nt, 2);
    for t = 1:nt
        k = find(acc_cum >= targets(t) - 1e-12, 1); if isempty(k), k = numel(order); end
        keep{t} = order(1:k); n_pix(t) = k; pur(t, :) = [min(purity(keep{t})) max(purity(keep{t}))];
    end
    % rule: class with the largest summed normalised training distribution on each kept pixel
    P1 = cell(nt, 1); for t = 1:nt, P1{t} = zeros(n_pix(t), numel(classes)); end
    for s = 1:1000:n_tr
        q = s:min(s + 999, n_tr); Z = double(cam(X, itr(q), geo));
        for t = 1:nt
            Q = Z(keep{t}, :); p = sum(Q, 1); Q = Q ./ max(p, realmin); Q(:, p <= 0) = 0;
            for c = 1:numel(classes), P1{t}(:, c) = P1{t}(:, c) + sum(Q(:, ytr(q) == classes(c)), 2); end
        end
    end
    d1 = cell(nt, 1); for t = 1:nt, [~, k] = max(P1{t}, [], 2); d1{t} = classes(k); end
    % training accuracy (acceptance choice) and test accuracy
    Atr = zeros(nt, 1);
    for s = 1:1000:n_tr
        q = s:min(s + 999, n_tr); Z = double(cam(X, itr(q), geo));
        for t = 1:nt, Atr(t) = Atr(t) + sum(score(Z(keep{t}, :), d1{t}, ytr(q))); end
    end
    Atr = Atr / n_tr;
    A450 = zeros(nt, 1); Aall = A450; Aout = A450; accept = A450;
    for t = 1:nt
        a = score(double(Zte(keep{t}, :)), d1{t}, yte);
        A450(t) = mean(a(pos)); Aall(t) = mean(a); Aout(t) = mean(a(iout));
        accept(t) = mean(sum(Zte(keep{t}, pos), 1));
    end
end

function a = score(Q, d, y)
% Accuracy of each image given that its photon passes the mask.
    p = sum(Q, 1); Q = Q ./ max(p, realmin); Q(:, p <= 0) = 0;
    a = sum(Q .* (d(:) == y(:)'), 1);
end
