import numpy as np


def first_click_race(clicks, kernel_class, label, tau, t_int):
    """FIRST_CLICK_RACE  Decide each test image from its recorded clicks.
    The kernels' acquisitions are merged on a common clock (time-division multiplexing).
    first[i]     : class named by the first click of image i (single shot; NaN if no click)
    trial_acc[i] : fraction of trials of length tau whose first click names the true class
    n_trials[i]  : number of trials with at least one click"""
    n_k, n_img = len(clicks), len(clicks[0])
    n_seg = int(np.floor(t_int / tau))
    first = np.full(n_img, np.nan); trial_acc = np.full(n_img, np.nan); n_trials = np.zeros(n_img)
    for i in range(n_img):
        t_first = np.full(n_k, np.inf)
        t_seg = np.full((n_k, n_seg), np.inf)        # first click of each kernel in each trial
        for j in range(n_k):
            t = np.sort(clicks[j][i])
            t = t[(t >= 0) & (t < t_int)]
            if t.size == 0:
                continue
            t_first[j] = t[0]
            seg = np.floor(t / tau) + 1
            keep = seg <= n_seg; t = t[keep]; seg = seg[keep]
            s, k = np.unique(seg, return_index=True)
            t_seg[j, s.astype(int) - 1] = t[k] - (s - 1) * tau
        jmin = np.argmin(t_first)
        if np.isfinite(t_first[jmin]):
            first[i] = kernel_class[jmin]
        jmin = np.argmin(t_seg, axis=0); tmin = t_seg[jmin, np.arange(n_seg)]
        ok = np.isfinite(tmin)
        n_trials[i] = np.count_nonzero(ok)
        if n_trials[i] > 0:
            trial_acc[i] = np.mean(kernel_class[jmin[ok]] == label[i])
    return first, trial_acc, n_trials
