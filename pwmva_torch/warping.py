"""Dynamic image warping (Hale 2013), port of module_warping.f90 subs
``error``, ``accumulate``, ``backtrack``, ``warping_2dd``, ``warping_misfit``.

The algorithm finds integer shifts u[i] such that g[i + u[i]] best aligns
with f[i], subject to a strain bound |Δu/Δi| ≤ 1/b. We use dynamic programming
on the error surface er[lag, i] = (f[i] - g[i+lag])^2.
"""
from __future__ import annotations
import numpy as np
from numba import njit


# -------------------------------------------------------------- 1D building blocks
@njit(cache=True)
def _error_1d(f: np.ndarray, g: np.ndarray, lag: int, erro: np.ndarray) -> None:
    """erro[l+lag, i] = (f[i] - g[i+l])^2 ; g is clamped at ends."""
    n = g.size
    for ix in range(n):
        for l in range(-lag, lag + 1):
            im = ix + l
            if im < 0:
                im = 0
            elif im >= n:
                im = n - 1
            erro[l + lag, ix] = (f[ix] - g[im]) ** 2


@njit(cache=True)
def _accumulate(direction: int, b: int, e: np.ndarray, d: np.ndarray) -> None:
    """Forward (dir=+1) or backward (dir=-1) DP accumulation (Fortran ``accumulate``)."""
    nl, ni = e.shape
    d[:, :] = 0.0
    if direction > 0:
        ib, ie, is_ = 0, ni - 1, 1
    else:
        ib, ie, is_ = ni - 1, 0, -1

    i = ib
    while True:
        ji = i - is_
        if ji < 0: ji = 0
        elif ji > ni - 1: ji = ni - 1
        jb = i - is_ * b
        if jb < 0: jb = 0
        elif jb > ni - 1: jb = ni - 1

        for l in range(nl):
            lm1 = l - 1 if l - 1 >= 0 else 0
            lp1 = l + 1 if l + 1 < nl else nl - 1
            dm = d[lm1, jb]
            di = d[l, ji]
            dp = d[lp1, jb]
            # Sum intermediate errors for lag-changing paths (ji to jb, stepping by -is)
            kb = ji
            while True:
                dm += e[lm1, kb]
                dp += e[lp1, kb]
                if kb == jb + is_:
                    break
                kb -= is_
                if is_ > 0 and kb < 0:
                    break
                if is_ < 0 and kb > ni - 1:
                    break
            # min3(dm, di, dp), ties preferring di
            if di <= dm:
                best = di if di <= dp else dp
            else:
                best = dm if dm <= dp else dp
            d[l, i] = best + e[l, i]

        if i == ie:
            break
        i += is_


@njit(cache=True)
def _backtrack(direction: int, b: int, lmin: int,
               d: np.ndarray, e: np.ndarray, u: np.ndarray) -> None:
    """Backtrack shifts from accumulated-error array (Fortran ``backtrack``).

    ``lmin`` is the lag value corresponding to array row 0 (typically -lag).
    Backtracking direction is OPPOSITE that used in accumulate.
    """
    nl, ni = e.shape
    if direction > 0:
        ib, ie, is_ = 0, ni - 1, 1
    else:
        ib, ie, is_ = ni - 1, 0, -1

    ii = ib
    # start: argmin over lag at column ii
    il = 0
    d1 = d[0, ii]
    for jl in range(1, nl):
        if d[jl, ii] < d1:
            d1 = d[jl, ii]
            il = jl
    u[ii] = il + lmin

    while ii != ie:
        ji = ii + is_
        if ji < 0: ji = 0
        elif ji > ni - 1: ji = ni - 1
        jb = ii + is_ * b
        if jb < 0: jb = 0
        elif jb > ni - 1: jb = ni - 1

        ilm1 = il - 1 if il - 1 >= 0 else 0
        ilp1 = il + 1 if il + 1 < nl else nl - 1
        dm = d[ilm1, jb]
        di = d[il, ji]
        dp = d[ilp1, jb]
        # accumulate intermediate errors along ji -> jb-is_, stepping by is_
        kb = ji
        while True:
            dm += e[ilm1, kb]
            dp += e[ilp1, kb]
            if kb == jb - is_:
                break
            kb += is_
            if is_ > 0 and kb > ni - 1:
                break
            if is_ < 0 and kb < 0:
                break

        if di <= dm:
            d1_ = di if di <= dp else dp
        else:
            d1_ = dm if dm <= dp else dp

        if d1_ != di:
            il = ilm1 if d1_ == dm else ilp1

        ii += is_
        u[ii] = il + lmin
        if il == ilm1 or il == ilp1:
            # lag changed: fill in b-1 intermediate i's with same lag
            kb = ji
            while True:
                if kb == jb - is_:
                    break
                kb += is_
                ii += is_
                if 0 <= ii < ni:
                    u[ii] = il + lmin


# -------------------------------------------------------------- 2D warping
@njit(cache=True)
def warping_2dd(csg1: np.ndarray, csg2: np.ndarray, lag: int, b: int) -> np.ndarray:
    """Port of module_warping.warping_2dd. Returns integer shift[nz, nx]
    such that csg2[iz + shift, ix] ≈ csg1[iz, ix]."""
    nz, nx = csg1.shape
    ns = 2 * lag + 1
    shift = np.zeros((nz, nx), dtype=np.int32)
    dv = np.zeros((ns, nz, nx), dtype=np.float64)
    df = np.zeros((ns, nz), dtype=np.float64)
    dr = np.zeros_like(df)
    erx = np.zeros((ns, nx), dtype=np.float64)
    dfr = np.zeros_like(erx)
    drr = np.zeros_like(erx)
    tmp = np.zeros((ns, nz), dtype=np.float64)

    # Step 1: z-direction accumulation at each x column
    for ix in range(nx):
        _error_1d(csg1[:, ix], csg2[:, ix], lag, tmp)   # reuse tmp as error array
        dv[:, :, ix] = tmp
        _accumulate(+1, b, tmp, df)
        _accumulate(-1, b, tmp, dr)
        dv[:, :, ix] = df + dr - tmp

    # Step 2: x-direction smoothing at each z row
    for iz in range(nz):
        erx[:, :] = dv[:, iz, :]
        _accumulate(+1, 1, erx, dfr)
        _accumulate(-1, 1, erx, drr)
        dv[:, iz, :] = dfr + drr - erx

    # Step 3: forward accumulate in z then backtrack
    for ix in range(nx):
        tmp[:, :] = dv[:, :, ix]
        _accumulate(+1, b, tmp, df)
        shift_col = np.zeros(nz, dtype=np.int32)
        _backtrack(-1, b, -lag, df, tmp, shift_col)
        shift[:, ix] = shift_col

    return shift


# -------------------------------------------------------------- wrapper
def normalize_cols(a: np.ndarray) -> np.ndarray:
    """Trace-by-trace L2 normalization (matches Fortran ``normalize`` per trace)."""
    out = np.zeros_like(a, dtype=np.float32)
    for ix in range(a.shape[1]):
        s = np.sqrt((a[:, ix] ** 2).sum())
        if s > 1e-20:
            out[:, ix] = a[:, ix] / s
    return out


def _warp_one(args):
    """Worker for ProcessPool: warp one (ip) column-set against pilot."""
    ff, pilot, lagz, b = args
    return warping_2dd(ff, pilot, lagz, b)


def warping_misfit_parallel(image_tot: np.ndarray, is_pilot_0: int,
                             lagz: int = 17, b: int = 6,
                             n_workers: int = 0) -> tuple[np.ndarray, float]:
    """Parallel warping_misfit using a ProcessPool over the ns dimension.

    n_workers: 0 means use min(ns, os.cpu_count()).
    """
    import os
    from concurrent.futures import ProcessPoolExecutor
    nz, nx, ns = image_tot.shape
    pilot = normalize_cols(image_tot[:, :, is_pilot_0])
    ffs = [normalize_cols(image_tot[:, :, ip]) for ip in range(ns)]
    n = n_workers if n_workers > 0 else min(ns, max(1, os.cpu_count() or 1))
    args = [(ffs[ip], pilot, lagz, b) for ip in range(ns)]
    shift_out = np.zeros((nz, nx, ns), dtype=np.int32)
    with ProcessPoolExecutor(max_workers=n) as ex:
        for ip, sh in enumerate(ex.map(_warp_one, args)):
            shift_out[:, :, ip] = sh
    misfit = float(np.sum(shift_out.astype(np.float64) ** 2))
    return shift_out, misfit


def warping_misfit(image_tot: np.ndarray, is_pilot_0: int,
                   lagz: int = 17, b: int = 6) -> tuple[np.ndarray, float]:
    """Compute shift(z, x, p) between each p-image and the pilot.

    Parameters
    ----------
    image_tot : (nz, nx, ns)
    is_pilot_0 : 0-based pilot index
    lagz : max |z-shift| in grid cells
    b : strain bound (|Δu/Δi| ≤ 1/b)

    Returns
    -------
    shift : (nz, nx, ns) int32 shift_out[iz,ix,is] s.t.
            image_tot[iz+shift, ix, is_pilot] ≈ image_tot[iz, ix, is]
            (matches Fortran ``warping_2dd(ff=self, gg=pilot)`` convention)
    misfit : sum(shift^2) scalar
    """
    nz, nx, ns = image_tot.shape
    shift_out = np.zeros((nz, nx, ns), dtype=np.int32)

    pilot = normalize_cols(image_tot[:, :, is_pilot_0])
    for ip in range(ns):
        ff = normalize_cols(image_tot[:, :, ip])
        shift_out[:, :, ip] = warping_2dd(ff, pilot, lagz, b)
    misfit = float(np.sum(shift_out.astype(np.float64) ** 2))
    return shift_out, misfit
