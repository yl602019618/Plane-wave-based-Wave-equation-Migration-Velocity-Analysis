"""Faithful Python port of the 2D acoustic FD solver in
pwmva_package/src/core/module_{a2d,fd2d,boundary2d,pw1a2d}.f90.

Scheme: 2nd-order time, 4th-order space (``fd_order=24``) + ABC damping.
All indexing follows the Fortran convention but in 0-based NumPy arrays.

Grid layout
-----------
The Fortran code pads the physical (nz, nx) model with ``npml`` cells on all
four sides, giving a padded grid of shape (nz_pml, nx_pml)::

    nz_pml = nz + 2*npml
    nx_pml = nx + 2*npml

Physical region in padded coords is ``[npml:npml+nz, npml:npml+nx]`` (Python).
"""
from __future__ import annotations
from dataclasses import dataclass

import numpy as np
from numba import njit, prange

# ---------- Taylor coefficients for 4th-order Laplacian (module_global.f90) -
C41 = -2.5
C42 = 4.0 / 3.0
C43 = -1.0 / 12.0
C1T2 = C41 * 2.0  # = -5.0


# ------------------------------------------------------------- ABC damping
def abc_damp2d(nx: int, nz: int, npml: int, dx: float, cmin: float) -> np.ndarray:
    """Replicates ``abc_get_damp2d`` in module_boundary2d.f90."""
    damp = np.zeros((nz + 2 * npml, nx + 2 * npml), dtype=np.float32)
    a = (npml - 1) * dx
    kappa = 3.0 * cmin * np.log(1.0e7) / (2.0 * a)
    damp1d = kappa * (np.arange(npml) * dx / a) ** 2  # damp1d[0]=0, grows outward

    # Left/right pads
    for ix in range(npml):
        damp[:, npml - ix - 1] = damp1d[ix]
        damp[:, nx + npml + ix] = damp1d[ix]
    # Top/bottom pads (do not overwrite corners already set)
    for iz in range(npml):
        lo = npml - iz
        hi = nx + npml + iz
        damp[npml - iz - 1, lo:hi] = damp1d[iz]
        damp[nz + npml + iz, lo:hi] = damp1d[iz]
    return damp


# ------------------------------------------------------------- precomputed coef
@dataclass
class FDCoefs:
    """Pre-computed per-cell coefficients used every time step."""
    alpha: np.ndarray   # (v*dt/dx)^2
    temp1: np.ndarray   # 2 + C1T2*alpha - kappa
    temp2: np.ndarray   # 1 - kappa
    beta_dt: np.ndarray  # (v*dt)^2  (source injection weight)
    npml: int
    nz: int
    nx: int
    dx: float
    dt: float


def build_coefs(v: np.ndarray, dx: float, dt: float, npml: int) -> FDCoefs:
    """v is the physical velocity (nz, nx). Pads by replicating edges into PML."""
    nz, nx = v.shape
    v_pad = np.zeros((nz + 2 * npml, nx + 2 * npml), dtype=np.float32)
    v_pad[npml:npml + nz, npml:npml + nx] = v
    v_pad[:npml, :] = v_pad[npml:npml + 1, :]
    v_pad[npml + nz:, :] = v_pad[npml + nz - 1:npml + nz, :]
    v_pad[:, :npml] = v_pad[:, npml:npml + 1]
    v_pad[:, npml + nx:] = v_pad[:, npml + nx - 1:npml + nx]

    damp = abc_damp2d(nx, nz, npml, dx, float(v.min()))
    alpha = (v_pad * dt / dx) ** 2
    kappa = damp * dt
    temp1 = (2.0 + C1T2 * alpha - kappa).astype(np.float32)
    temp2 = (1.0 - kappa).astype(np.float32)
    beta_dt = (v_pad * dt) ** 2
    return FDCoefs(alpha.astype(np.float32), temp1, temp2,
                   beta_dt.astype(np.float32), npml, nz, nx, dx, dt)


# ------------------------------------------------------------- FD kernel (24)
@njit(cache=True, parallel=True, fastmath=True)
def step_24(p, p0, p1, temp1, temp2, alpha):
    """One time step of 2nd-time / 4th-space acoustic. Updates p in place.

    Active region is the full padded grid except 2-cell border (matches
    ``a2d_abc_kernal_whole`` with ``fd_order=24``, Fortran indices 3..nx_pml-2).
    """
    nz_pml, nx_pml = p.shape
    for ix in prange(2, nx_pml - 2):
        for iz in range(2, nz_pml - 2):
            lap4 = (p1[iz, ix + 1] + p1[iz, ix - 1]
                    + p1[iz + 1, ix] + p1[iz - 1, ix])
            lap8 = (p1[iz, ix + 2] + p1[iz, ix - 2]
                    + p1[iz + 2, ix] + p1[iz - 2, ix])
            p[iz, ix] = (temp1[iz, ix] * p1[iz, ix]
                         - temp2[iz, ix] * p0[iz, ix]
                         + alpha[iz, ix] * (C42 * lap4 + C43 * lap8))


# ------------------------------------------------------------- plane-wave source
def hanning(n: int) -> np.ndarray:
    """Matches the Fortran ``hanning(n)`` helper: window of length n starting at 0."""
    k = np.arange(n, dtype=np.float32)
    return (0.5 - 0.5 * np.cos(2.0 * np.pi * k / max(n - 1, 1))).astype(np.float32)


def make_taper(nx: int, ntaper: int) -> np.ndarray:
    """Replicates the x-edge taper from ``setup_source_receiver``."""
    taper = np.ones(nx, dtype=np.float32)
    n2 = ntaper * 2
    if n2 > 0:
        taper[:n2] = hanning(n2)
        taper[nx - n2:] = hanning(n2)[::-1]
    return taper


def ricker(nw: int, dt: float, f: float) -> np.ndarray:
    """Zero-phase Ricker wavelet centered at 1/f seconds, length nw."""
    t0 = 1.0 / f
    t = np.arange(nw) * dt
    a = (np.pi * f * (t - t0)) ** 2
    return ((1 - 2 * a) * np.exp(-a)).astype(np.float32)


# ------------------------------------------------------------- modeling
def pw_forward(v, source, p_ray, xref_m, zp1_m, xg_m, zg_m,
               dx, dt, nt, npml,
               taper_grid: int = 80, record: bool = True,
               save_wavefield_every: int = 0):
    """Plane-wave source modeling (port of ``modeling`` in module_pw1a2d.f90).

    Parameters
    ----------
    v : (nz, nx) float32 velocity
    source : (nw,) Ricker wavelet
    p_ray : ray parameter p (s/m) for this plane wave
    xref_m, zp1_m : reference x and injection depth (meters)
    xg_m, zg_m : receiver positions (meters), arrays length ng
    record : if True, return seismogram (nt, ng)
    save_wavefield_every : >0 stores source wavefield subsampled in time for migration

    Returns
    -------
    seis : (nt, ng) float32 or None
    wfs  : (nt_rec, nz, nx) float32 wavefield snapshots (physical region) or None
    """
    co = build_coefs(v, dx, dt, npml)
    nz_pml, nx_pml = co.temp1.shape
    nx, nz = co.nx, co.nz

    p0 = np.zeros((nz_pml, nx_pml), dtype=np.float32)
    p1 = np.zeros_like(p0)
    p = np.zeros_like(p0)

    zp1 = int(round(zp1_m / dx)) + npml
    xref_grid = xref_m  # xref stored as meters; delay formula uses meters
    taper = make_taper(nx, taper_grid)

    # Precompute integer delays for each x column in the physical domain.
    # Fortran: it_delay = nint(p*((ix-1-npml)*dx - xref)/dt), ix 1-based -> iix = ix-1-npml
    iix = np.arange(nx, dtype=np.float32)
    delay = np.round(p_ray * (iix * dx - xref_grid) / dt).astype(np.int32)

    ng = xg_m.size
    igx = (np.round(xg_m / dx).astype(np.int32)) + npml
    igz = (np.round(zg_m / dx).astype(np.int32)) + npml

    seis = np.zeros((nt, ng), dtype=np.float32) if record else None
    wfs = None
    if save_wavefield_every > 0:
        n_rec = nt // save_wavefield_every + 1
        wfs = np.zeros((n_rec, nz, nx), dtype=np.float32)

    nw = source.size
    for it in range(nt):
        step_24(p, p0, p1, co.temp1, co.temp2, co.alpha)
        # plane-wave source: vectorized over x
        itt = it - delay
        mask = (itt >= 0) & (itt < nw)
        if mask.any():
            cols = np.where(mask)[0]
            s_vals = source[itt[cols]]
            p[zp1, cols + npml] += co.beta_dt[zp1, cols + npml] * s_vals * taper[cols]

        if record:
            seis[it, :] = p[igz, igx]

        if save_wavefield_every > 0 and (it % save_wavefield_every == 0):
            idx = it // save_wavefield_every
            wfs[idx] = p[npml:npml + nz, npml:npml + nx]

        # refresh: p0 <- p1, p1 <- p
        p0, p1, p = p1, p, p0
    return seis, wfs


def pw_migrate(v, source, p_ray, xref_m, zp1_m, xg_m, zg_m,
               seis_obs, dx, dt, nt, npml,
               taper_grid: int = 40, dt_record: int = 6):
    """Plane-wave RTM (port of ``rtm`` in module_pw1a2d.f90).

    - Forward-propagate plane-wave source; snapshot ``wfs`` every ``dt_record`` steps.
    - Back-propagate observed data injected at receivers; snapshot ``wfr``.
    - Image = sum_t wfs(t) * wfr(t) (zero-lag crosscorrelation).
    """
    co = build_coefs(v, dx, dt, npml)
    nz_pml, nx_pml = co.temp1.shape
    nx, nz = co.nx, co.nz

    zp1 = int(round(zp1_m / dx)) + npml
    taper = make_taper(nx, taper_grid)
    iix = np.arange(nx, dtype=np.float32)
    delay = np.round(p_ray * (iix * dx - xref_m) / dt).astype(np.int32)

    ng = xg_m.size
    igx = (np.round(xg_m / dx).astype(np.int32)) + npml
    igz = (np.round(zg_m / dx).astype(np.int32)) + npml

    n_rec = nt // dt_record + 1
    wfs = np.zeros((n_rec, nz, nx), dtype=np.float32)
    wfr = np.zeros((n_rec, nz, nx), dtype=np.float32)

    # ---- source-side forward
    p0 = np.zeros((nz_pml, nx_pml), dtype=np.float32)
    p1 = np.zeros_like(p0); p = np.zeros_like(p0)
    nw = source.size
    for it in range(nt):
        step_24(p, p0, p1, co.temp1, co.temp2, co.alpha)
        itt = it - delay
        mask = (itt >= 0) & (itt < nw)
        if mask.any():
            cols = np.where(mask)[0]
            p[zp1, cols + npml] += co.beta_dt[zp1, cols + npml] * source[itt[cols]] * taper[cols]
        if it % dt_record == 0:
            wfs[it // dt_record] = p[npml:npml + nz, npml:npml + nx]
        p0, p1, p = p1, p, p0

    # ---- receiver-side backward (time reversed injection)
    p0[:] = 0; p1[:] = 0; p[:] = 0
    for it in range(nt - 1, -1, -1):
        step_24(p, p0, p1, co.temp1, co.temp2, co.alpha)
        # inject reversed residual
        p[igz, igx] += co.beta_dt[igz, igx] * seis_obs[it, :]
        if it % dt_record == 0:
            wfr[it // dt_record] = p[npml:npml + nz, npml:npml + nx]
        p0, p1, p = p1, p, p0

    img = np.einsum("tij,tij->ij", wfs, wfr).astype(np.float32)
    return img, wfs, wfr


# ------------------------------------------------------------- wavepath kernel
@njit(cache=True, parallel=True, fastmath=True)
def _pertubation_ic2(qfield, refl_pad, beta_dt, p1):
    """Port of ``pertubation(ic=2, ...)``: Laplacian-of-source scattering.

    q(iz,ix) += (p1[iz-1,ix] + p1[iz+1,ix] + p1[iz,ix-1] + p1[iz,ix+1]
                 - 4*p1[iz,ix]) * refl(iz,ix) * beta_dt(iz,ix)
    """
    nz_pml, nx_pml = qfield.shape
    for ix in prange(1, nx_pml - 1):
        for iz in range(1, nz_pml - 1):
            lap = (p1[iz - 1, ix] + p1[iz + 1, ix]
                   + p1[iz, ix - 1] + p1[iz, ix + 1] - 4.0 * p1[iz, ix])
            qfield[iz, ix] += lap * refl_pad[iz, ix] * beta_dt[iz, ix]


def pw_wavepath(v, source, p_ray, xref_m, zp1_m, xg_m, zg_m,
                seis_obs, refl, dx, dt, nt, npml,
                taper_grid: int = 40, dt_record: int = 6):
    """Port of ``rtm_wavepath`` in module_pw1a2d.f90.

    Computes the imgr = Σ_t pq(t) * ppb_stored(t) kernel: receiver-side
    background × source-side Born (driven by virtual reflectivity ``refl``).

    Parameters
    ----------
    v : (nz, nx) smooth velocity for Green's functions
    refl : (nz, nx) virtual reflectivity (typically = smoothed shift field)
    others : same as ``pw_migrate``
    """
    co = build_coefs(v, dx, dt, npml)
    nz_pml, nx_pml = co.temp1.shape
    nx, nz = co.nx, co.nz

    zp1 = int(round(zp1_m / dx)) + npml
    taper = make_taper(nx, taper_grid)
    iix = np.arange(nx, dtype=np.float32)
    delay = np.round(p_ray * (iix * dx - xref_m) / dt).astype(np.int32)

    ng = xg_m.size
    igx = (np.round(xg_m / dx).astype(np.int32)) + npml
    igz = (np.round(zg_m / dx).astype(np.int32)) + npml

    # pad refl
    refl_pad = np.zeros((nz_pml, nx_pml), dtype=np.float32)
    refl_pad[npml:npml + nz, npml:npml + nx] = refl.astype(np.float32)

    n_rec = nt // dt_record + 1
    pp_store = np.zeros((n_rec, nz, nx), dtype=np.float32)
    ppb_store = np.zeros((n_rec, nz, nx), dtype=np.float32)

    # ----- forward: pp (background) + ppb (Born)
    pp0 = np.zeros((nz_pml, nx_pml), dtype=np.float32)
    pp1 = np.zeros_like(pp0); pp = np.zeros_like(pp0)
    pb0 = np.zeros_like(pp0); pb1 = np.zeros_like(pp0); pb = np.zeros_like(pp0)
    nw = source.size
    for it in range(nt):
        step_24(pp, pp0, pp1, co.temp1, co.temp2, co.alpha)
        itt = it - delay
        mask = (itt >= 0) & (itt < nw)
        if mask.any():
            cols = np.where(mask)[0]
            pp[zp1, cols + npml] += co.beta_dt[zp1, cols + npml] * source[itt[cols]] * taper[cols]
        step_24(pb, pb0, pb1, co.temp1, co.temp2, co.alpha)
        _pertubation_ic2(pb, refl_pad, co.beta_dt, pp1)
        if it % dt_record == 0:
            k = it // dt_record
            pp_store[k] = pp[npml:npml + nz, npml:npml + nx]
            ppb_store[k] = pb[npml:npml + nz, npml:npml + nx]
        pp0, pp1, pp = pp1, pp, pp0
        pb0, pb1, pb = pb1, pb, pb0

    # ----- backward: pq (background) + pqb (Born)
    pq0 = np.zeros_like(pp0); pq1 = np.zeros_like(pp0); pq = np.zeros_like(pp0)
    pqb0 = np.zeros_like(pp0); pqb1 = np.zeros_like(pp0); pqb = np.zeros_like(pp0)
    imgr = np.zeros((nz, nx), dtype=np.float32)
    imgs = np.zeros((nz, nx), dtype=np.float32)

    for it in range(nt - 1, -1, -1):
        step_24(pq, pq0, pq1, co.temp1, co.temp2, co.alpha)
        pq[igz, igx] += co.beta_dt[igz, igx] * seis_obs[it, :]
        step_24(pqb, pqb0, pqb1, co.temp1, co.temp2, co.alpha)
        _pertubation_ic2(pqb, refl_pad, co.beta_dt, pq1)
        if it % dt_record == 0:
            k = it // dt_record
            imgr += pq[npml:npml + nz, npml:npml + nx] * ppb_store[k]
            imgs += pqb[npml:npml + nz, npml:npml + nx] * pp_store[k]
        pq0, pq1, pq = pq1, pq, pq0
        pqb0, pqb1, pqb = pqb1, pqb, pqb0

    # Fortran output: normalize(imgr)
    mx = np.abs(imgr).max()
    if mx > 0:
        imgr = imgr / mx
    return imgr.astype(np.float32), imgs.astype(np.float32)
