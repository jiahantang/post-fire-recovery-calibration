"""Offsets in months. Index zero of post represents month +1."""

import numpy as np


def outcome(post, burn, theta):
    n, t = post.shape
    first = np.zeros(n, int)
    confirm = np.zeros(n, int)
    cause = np.zeros(n, int)
    streak = np.zeros(n, int)
    gap = np.zeros(n, int)
    for j in range(t):
        m = j + 1
        rb = (cause == 0) & (burn[:, j] > 0) & (m > 2)
        first[rb] = m
        cause[rb] = 2
        x = post[:, j]
        valid = np.isfinite(x)
        gap = np.where(valid, 0, gap + 1)
        streak[(valid & (x < theta)) | (gap > 2)] = 0
        good = valid & (x >= theta) & (cause == 0)
        first[good & (streak == 0)] = m
        streak[good] += 1
        recovered = good & (streak == 3)
        confirm[recovered] = m
        cause[recovered] = 1
    first[cause == 0] = 0
    return first, cause, confirm


def legacy_landmark(out, L, last, H=60):
    first, cause, confirmation = out
    cutoff = np.minimum(H, np.asarray(last) - 2 - L)
    if np.any(cutoff <= 0):
        raise ValueError("No follow-up")
    early = np.where(first <= L, cause, 0)
    cross = (early == 1) & (confirmation > L)
    event = np.where((first > L) & (first <= L + cutoff), cause, 0)
    tau = np.where(event > 0, first - L, cutoff)
    return event, tau, early, cross


def ratios(values):
    # Month -36 has the same calendar month as month 0.
    base = np.nanmedian(values[:, :36].reshape(len(values), 3, 12), axis=1)
    denom = base[:, np.arange(values.shape[1]) % 12]
    return np.divide(values, denom, out=np.full_like(values, np.nan), where=denom != 0)


def inputs(raw, ratio, L, t0):
    offsets = np.r_[np.arange(-36, 0), np.arange(1, L + 1)]
    time = t0[:, None] + offsets
    assert (time <= t0[:, None] + L).all()
    ix = 36 + offsets
    z = raw[:, ix, 3:7].copy()
    mean = np.nanmean(z[:, :36], axis=1, keepdims=True)
    std = np.nanstd(z[:, :36], axis=1, keepdims=True)
    norm = (z - mean) / np.where(std > 0, std, np.nan)
    month = time % 12 * (np.pi / 6)
    seq = np.concatenate(
        [
            raw[:, ix, :3],
            ratio[:, ix, None],
            norm,
            np.sin(month)[..., None],
            np.cos(month)[..., None],
            np.broadcast_to(offsets, time.shape)[..., None],
        ],
        axis=2,
    )
    dnbr = np.nanmedian(raw[:, 33:36, 2], axis=1) - np.nanmin(raw[:, 37:39, 2], axis=1)
    return seq.astype("float32"), time, dnbr


def landmark(out, L, last, H=60):
    onset, cause, confirm = out
    month = np.where(cause == 1, confirm, onset)
    event, tau, early, _ = legacy_landmark((month, cause, confirm), L, last, H)
    return event, tau, early, (cause == 1) & (onset <= L) & (confirm > L)


def onsets(t0, out, event):
    """Calendar YYYYMM, descriptive only, never placed in input channels."""
    import pandas as pd

    idx = t0 + out[0]
    dates = pd.array((2001 + idx // 12) * 100 + idx % 12 + 1, dtype="Int32")
    dates[event != 1] = pd.NA
    return dates
