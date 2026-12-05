%% Trained absorbing mask fitted on all training images
% As the trained-mask part of masked_cameras.m (masked_camera_trained.m unchanged), with all 18,065
% training images of digits 2, 4, 7 instead of 3,000 per class; scored on the 450 and all 3,042 test images.
% Needs about 5 GB of memory. Writes ../results/full_training/trained_mask_all.csv.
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

Ztr = cam(mn.training.images, iall, geo); y_tr = ytr(iall);
Zte = double(cam(mn.test.images, ite, geo)); y_te = yte(ite);
clear mn
[w, d] = masked_camera_trained(Ztr, y_tr);
clear Ztr
d(isnan(d)) = -1;
pass = sum(w .* Zte, 1);
acc = sum(w .* Zte .* (d(:) == y_te), 1) ./ max(pass, realmin); acc(pass <= 0) = 0;
fprintf('Trained mask, all %d training images: %d pixels transmitting | 450 test %.2f %% at %.4f %% passing | all %d test %.2f %% at %.4f %% passing\n', ...
    numel(iall), nnz(w > 0), 100 * mean(acc(pos)), 100 * mean(pass(pos)), numel(ite), 100 * mean(acc), 100 * mean(pass));
writetable(table({'trained_mask'}, 100 * mean(acc(pos)), 100 * mean(acc), 100 * mean(pass(pos)), 100 * mean(pass), nnz(w > 0), ...
    'VariableNames', {'line', 'accuracy_450', 'accuracy_all', 'passing_450', 'passing_all', 'n_pixels'}), fullfile(out, 'trained_mask_all.csv'));
fprintf('Done in %.1f min\n', toc(t0) / 60);

function Z = cam(X, ii, geo)
% Fourier-plane photon distributions (pixels x images, centred order), as masked_cameras.m.
    N = geo.N; Z = zeros(N^2, numel(ii), 'single');
    for s = 1:1000:numel(ii)
        q = s:min(s + 999, numel(ii));
        P = camera_distributions(digit_fields(X(:, :, ii(q)), geo), zeros(geo.G), geo, 'lens');
        Z(:, q) = single(reshape(fftshift(fftshift(reshape(P, N, N, []), 1), 2), N^2, []));
    end
end
