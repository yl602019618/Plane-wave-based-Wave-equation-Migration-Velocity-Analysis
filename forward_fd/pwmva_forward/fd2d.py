"""Acoustic 2D FD modeling with free-surface (FS) boundary to strictly match Fortran
add_FS in pwmva_package/src/core/module_pw1a2d.f90.

Differences vs fd2d.py:
- After source injection each timestep, if isFS: apply Dirichlet p=0 at row npml and
  odd-mirror the `fs_thick` rows above from the `fs_thick` rows below.
- Source row shifted 1 grid cell deeper (zp1 = npml + zp1_model + 1).
- Receiver row shifted 1 grid cell deeper.
- For fd_order=28: fs_thick = (28-20)/2 = 4.
"""
import numpy as np
from numba import njit, prange

C81 = -205.0/72.0
C82 = 8.0/5.0
C83 = -1.0/5.0
C84 = 8.0/315.0
C85 = -1.0/560.0


def build_damp(nx, nz, npml, dx, vmin):
    nx_pml = nx + 2*npml
    nz_pml = nz + 2*npml
    a = (npml - 1) * dx
    kappa = 3.0 * vmin * np.log(10000000.0) / (2.0 * a)
    damp1d = np.zeros(npml, dtype=np.float64)
    for ix in range(npml):
        xa = ix * dx / a
        damp1d[ix] = kappa * xa * xa
    damp = np.zeros((nz_pml, nx_pml), dtype=np.float64)
    for ix0 in range(npml):
        col_left = npml - 1 - ix0
        col_right = nx + npml + ix0
        for iz in range(nz_pml):
            damp[iz, col_left] = damp1d[ix0]
            damp[iz, col_right] = damp1d[ix0]
    for iz0 in range(npml):
        start_ix0 = npml - iz0
        end_ix0 = nx + npml + iz0 - 1
        row_top = npml - 1 - iz0
        row_bot = nz + npml + iz0
        for ix0 in range(start_ix0, end_ix0 + 1):
            damp[row_top, ix0] = damp1d[iz0]
            damp[row_bot, ix0] = damp1d[iz0]
    return damp


@njit(parallel=True, fastmath=True, cache=True)
def step_abc_28(p, p0, p1, temp1, temp2, alpha):
    nz, nx = p.shape
    for iz in prange(4, nz-4):
        for ix in range(4, nx-4):
            p[iz, ix] = (temp1[iz, ix]*p1[iz, ix] - temp2[iz, ix]*p0[iz, ix]
                        + alpha[iz, ix]*(
                            C82*(p1[iz, ix+1]+p1[iz, ix-1]+p1[iz+1, ix]+p1[iz-1, ix])
                          + C83*(p1[iz, ix+2]+p1[iz, ix-2]+p1[iz+2, ix]+p1[iz-2, ix])
                          + C84*(p1[iz, ix+3]+p1[iz, ix-3]+p1[iz+3, ix]+p1[iz-3, ix])
                          + C85*(p1[iz, ix+4]+p1[iz, ix-4]+p1[iz+4, ix]+p1[iz-4, ix])))


@njit(fastmath=True, cache=True)
def inject_plane_source(p, zp1, npml, nx_model, dx, dt, p_ray, xref_1, src, it, nt, taper, beta_dt):
    for ix_model in range(nx_model):
        off = p_ray * (ix_model * dx - xref_1) / dt
        if off >= 0.0:
            it_delay = int(np.floor(off + 0.5))
        else:
            it_delay = -int(np.floor(-off + 0.5))
        itt = it - it_delay
        if itt >= 1 and itt <= nt:
            ix_g = npml + ix_model
            p[zp1, ix_g] += beta_dt[zp1, ix_g] * src[itt-1] * taper[ix_model]


@njit(fastmath=True, cache=True)
def apply_fs(p, npml, fs_thick):
    nx = p.shape[1]
    for ix in range(nx):
        p[npml, ix] = 0.0
    for iz in range(1, fs_thick+1):
        for ix in range(nx):
            p[npml-iz, ix] = -p[npml+iz, ix]


def make_taper(nx, ntaper):
    taper = np.ones(nx, dtype=np.float32)
    n2 = ntaper * 2
    i = np.arange(n2, dtype=np.float32)
    ramp_up = 0.5 - 0.5*np.cos(np.pi * i / (n2 - 1))
    taper[:n2] = ramp_up
    taper[nx-n2:] = ramp_up[::-1]
    return taper


def run_modeling_fs(v, npml, dx, dt, nt, src, p_ray, xref_1, rec_ix_model,
                    xs_taper_grid=80, zp1_model=0, isFS=True, fs_thick=4):
    """Same as run_modeling but adds free-surface mirror after source injection.

    When isFS=True: source row = npml + zp1_model + 1 (one row deeper).
                    receiver row = npml + 1 (one row deeper than z=0).
    """
    nz, nx = v.shape
    nz_pml = nz + 2*npml
    nx_pml = nx + 2*npml

    v_ext = np.empty((nz_pml, nx_pml), dtype=np.float32)
    v_ext[npml:npml+nz, npml:npml+nx] = v
    for iz in range(npml):
        v_ext[iz, npml:npml+nx] = v[0, :]
        v_ext[npml+nz+iz, npml:npml+nx] = v[-1, :]
    for ix in range(npml):
        v_ext[:, ix] = v_ext[:, npml]
        v_ext[:, npml+nx+ix] = v_ext[:, npml+nx-1]

    dtdx = dt / dx
    alpha = (v_ext * dtdx) ** 2
    beta_dt = (v_ext * dt) ** 2
    vmin = float(v_ext.min())
    damp = build_damp(nx, nz, npml, dx, vmin).astype(np.float32)
    kappa = damp * dt
    c1t2 = C81 * 2.0
    temp1 = (2.0 + c1t2*alpha - kappa).astype(np.float32)
    temp2 = (1.0 - kappa).astype(np.float32)
    alpha = alpha.astype(np.float32)

    p0 = np.zeros((nz_pml, nx_pml), dtype=np.float32)
    p1 = np.zeros_like(p0)
    p = np.zeros_like(p0)

    taper = make_taper(nx, xs_taper_grid)

    # Fortran: zp1 = nint(s%zp1/dx) + 1 + npml (1-based). With isFS: zp1 += 1.
    # In 0-based: zp1_grid = npml + zp1_model. If isFS, zp1_grid += 1.
    zp1 = npml + zp1_model + (1 if isFS else 0)
    # receiver z: Fortran igz = npml + int(zg/dx) + 1 (1-based); with FS +=1.
    # assuming zg=0: 0-based iz_rec = npml + (1 if isFS else 0).
    iz_rec = npml + (1 if isFS else 0)
    ng = len(rec_ix_model)
    rec_ix_grid = np.asarray(rec_ix_model, dtype=np.int64) + npml
    seis = np.zeros((nt, ng), dtype=np.float32)

    nw = src.size
    for it in range(1, nt+1):
        step_abc_28(p, p0, p1, temp1, temp2, alpha)
        inject_plane_source(p, zp1, npml, nx, dx, dt, p_ray, xref_1, src, it, nw, taper, beta_dt)
        if isFS:
            apply_fs(p, npml, fs_thick)
        for ig in range(ng):
            seis[it-1, ig] = p[iz_rec, rec_ix_grid[ig]]
        p0, p1, p = p1, p, p0
        p.fill(0.0)
    return seis
