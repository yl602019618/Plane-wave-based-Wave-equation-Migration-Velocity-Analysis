"""GPU port of pwmva_py/fd2d.py using PyTorch (initial single-batch version, B=1).

Maintains numerical equivalence with the Numba reference within fp32 tolerance.
The 4th-order spatial Laplacian is implemented as a 5x5 cross-shaped conv2d
(center coefficient is folded into ``temp1`` exactly like the Fortran code).

This file is a stepping stone for the batched (B=ns) implementation in T2.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from .fd2d import C41, C42, C43, abc_damp2d, make_taper


def _build_lap_kernel(device, dtype):
    """5x5 cross-shaped stencil; center is 0 (absorbed into temp1 = 2 + C1T2*alpha - kappa)."""
    K = torch.zeros((1, 1, 5, 5), device=device, dtype=dtype)
    K[0, 0, 2, 1] = C42;  K[0, 0, 2, 3] = C42
    K[0, 0, 1, 2] = C42;  K[0, 0, 3, 2] = C42
    K[0, 0, 2, 0] = C43;  K[0, 0, 2, 4] = C43
    K[0, 0, 0, 2] = C43;  K[0, 0, 4, 2] = C43
    return K


@dataclass
class TorchFDCoefs:
    alpha: torch.Tensor      # (H, W) on device
    temp1: torch.Tensor
    temp2: torch.Tensor
    beta_dt: torch.Tensor
    K_lap: torch.Tensor      # (1,1,5,5)
    npml: int
    nz: int
    nx: int
    dx: float
    dt: float
    device: torch.device
    dtype: torch.dtype


def build_coefs_torch(v, dx, dt, npml, device, dtype=torch.float32):
    """Build per-cell FD coefficients on the padded grid and move to device."""
    if isinstance(v, torch.Tensor):
        v_np = v.detach().cpu().numpy().astype(np.float32)
    else:
        v_np = np.asarray(v, dtype=np.float32)
    nz, nx = v_np.shape
    v_pad = np.zeros((nz + 2 * npml, nx + 2 * npml), dtype=np.float32)
    v_pad[npml:npml + nz, npml:npml + nx] = v_np
    v_pad[:npml, :] = v_pad[npml:npml + 1, :]
    v_pad[npml + nz:, :] = v_pad[npml + nz - 1:npml + nz, :]
    v_pad[:, :npml] = v_pad[:, npml:npml + 1]
    v_pad[:, npml + nx:] = v_pad[:, npml + nx - 1:npml + nx]

    damp = abc_damp2d(nx, nz, npml, dx, float(v_np.min()))
    alpha = (v_pad * dt / dx) ** 2
    kappa = damp * dt
    C1T2 = C41 * 2.0  # -5.0
    temp1 = (2.0 + C1T2 * alpha - kappa).astype(np.float32)
    temp2 = (1.0 - kappa).astype(np.float32)
    beta_dt = (v_pad * dt) ** 2

    def t(a):
        return torch.from_numpy(a.astype(np.float32)).to(device=device, dtype=dtype)

    return TorchFDCoefs(
        alpha=t(alpha), temp1=t(temp1), temp2=t(temp2), beta_dt=t(beta_dt),
        K_lap=_build_lap_kernel(device, dtype),
        npml=npml, nz=nz, nx=nx, dx=dx, dt=dt, device=device, dtype=dtype,
    )


def step_24_torch(p, p0, p1, co: TorchFDCoefs):
    """One time step. Updates ``p`` in place on the interior [2:H-2, 2:W-2].

    Border (2-cell) stays zero, matching ``a2d_abc_kernal_whole`` with fd_order=24.
    All buffers are (1, 1, H, W) tensors.
    """
    lap_sum = F.conv2d(p1, co.K_lap)  # (1,1,H-4,W-4) = C42*lap4 + C43*lap8
    p[0, 0, 2:-2, 2:-2] = (
        co.temp1[2:-2, 2:-2] * p1[0, 0, 2:-2, 2:-2]
        - co.temp2[2:-2, 2:-2] * p0[0, 0, 2:-2, 2:-2]
        + co.alpha[2:-2, 2:-2] * lap_sum[0, 0]
    )
    return p


def _build_inject_table(p_ray, xref_m, dx, dt, nt, nw, source_np, taper_np):
    """Pre-build a (nt, nx) source-injection table: source[it - delay[ix]] * taper[ix].

    Saves us the per-step ``np.where`` mask in the hot loop.
    """
    nx = taper_np.size
    iix = np.arange(nx, dtype=np.float32)
    delay = np.round(p_ray * (iix * dx - xref_m) / dt).astype(np.int32)
    it_arr = np.arange(nt)[:, None]
    itt = it_arr - delay[None, :]
    valid = (itt >= 0) & (itt < nw)
    table = np.zeros((nt, nx), dtype=np.float32)
    rows, cols = np.where(valid)
    table[rows, cols] = source_np[itt[rows, cols]] * taper_np[cols]
    return table


def pw_forward_torch(v, source, p_ray, xref_m, zp1_m, xg_m, zg_m,
                     dx, dt, nt, npml, taper_grid: int = 80,
                     record: bool = True, device=None, dtype=torch.float32,
                     save_wavefield_every: int = 0):
    """Plane-wave source forward modeling on GPU. Single plane wave (B=1)."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    co = build_coefs_torch(v, dx, dt, npml, device, dtype)
    H, W = co.temp1.shape
    nx, nz = co.nx, co.nz

    zp1 = int(round(zp1_m / dx)) + npml
    taper_np = make_taper(nx, taper_grid)
    inject_np = _build_inject_table(
        p_ray, xref_m, dx, dt, nt, source.size,
        source.astype(np.float32), taper_np,
    )
    inject = torch.from_numpy(inject_np).to(device=device, dtype=dtype)
    beta_row = co.beta_dt[zp1, npml:npml + nx]

    igx = (np.round(np.asarray(xg_m) / dx).astype(np.int32)) + npml
    igz = (np.round(np.asarray(zg_m) / dx).astype(np.int32)) + npml
    igx_t = torch.from_numpy(igx.astype(np.int64)).to(device)
    igz_t = torch.from_numpy(igz.astype(np.int64)).to(device)

    p0 = torch.zeros((1, 1, H, W), device=device, dtype=dtype)
    p1 = torch.zeros_like(p0)
    p = torch.zeros_like(p0)

    seis = torch.zeros((nt, igx.size), device=device, dtype=dtype) if record else None
    wfs = None
    if save_wavefield_every > 0:
        n_rec = nt // save_wavefield_every + 1
        wfs = torch.zeros((n_rec, nz, nx), device=device, dtype=dtype)

    for it in range(nt):
        step_24_torch(p, p0, p1, co)
        p[0, 0, zp1, npml:npml + nx] += beta_row * inject[it]
        if record:
            seis[it] = p[0, 0, igz_t, igx_t]
        if save_wavefield_every > 0 and (it % save_wavefield_every == 0):
            wfs[it // save_wavefield_every] = p[0, 0, npml:npml + nz, npml:npml + nx]
        p0, p1, p = p1, p, p0

    seis_out = seis.detach().cpu().numpy() if record else None
    wfs_out = wfs.detach().cpu().numpy() if wfs is not None else None
    return seis_out, wfs_out


def pw_migrate_torch(v, source, p_ray, xref_m, zp1_m, xg_m, zg_m,
                     seis_obs, dx, dt, nt, npml,
                     taper_grid: int = 40, dt_record: int = 6,
                     device=None, dtype=torch.float32):
    """Plane-wave RTM on GPU (single p, B=1). Mirrors ``fd2d.pw_migrate``."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    co = build_coefs_torch(v, dx, dt, npml, device, dtype)
    H, W = co.temp1.shape
    nx, nz = co.nx, co.nz

    zp1 = int(round(zp1_m / dx)) + npml
    taper_np = make_taper(nx, taper_grid)
    inject_np = _build_inject_table(
        p_ray, xref_m, dx, dt, nt, source.size,
        source.astype(np.float32), taper_np,
    )
    inject = torch.from_numpy(inject_np).to(device=device, dtype=dtype)
    beta_row = co.beta_dt[zp1, npml:npml + nx]

    igx = (np.round(np.asarray(xg_m) / dx).astype(np.int32)) + npml
    igz = (np.round(np.asarray(zg_m) / dx).astype(np.int32)) + npml
    igx_t = torch.from_numpy(igx.astype(np.int64)).to(device)
    igz_t = torch.from_numpy(igz.astype(np.int64)).to(device)
    seis_obs_t = torch.from_numpy(np.asarray(seis_obs, dtype=np.float32)).to(device=device, dtype=dtype)
    beta_recv = co.beta_dt[igz_t, igx_t]  # (ng,)

    n_rec = nt // dt_record + 1
    wfs = torch.zeros((n_rec, nz, nx), device=device, dtype=dtype)
    wfr = torch.zeros((n_rec, nz, nx), device=device, dtype=dtype)

    # ---- source-side forward
    p0 = torch.zeros((1, 1, H, W), device=device, dtype=dtype)
    p1 = torch.zeros_like(p0); p = torch.zeros_like(p0)
    for it in range(nt):
        step_24_torch(p, p0, p1, co)
        p[0, 0, zp1, npml:npml + nx] += beta_row * inject[it]
        if it % dt_record == 0:
            wfs[it // dt_record] = p[0, 0, npml:npml + nz, npml:npml + nx]
        p0, p1, p = p1, p, p0

    # ---- receiver-side backward (time-reversed injection)
    p0.zero_(); p1.zero_(); p.zero_()
    for it in range(nt - 1, -1, -1):
        step_24_torch(p, p0, p1, co)
        p[0, 0, igz_t, igx_t] += beta_recv * seis_obs_t[it]
        if it % dt_record == 0:
            wfr[it // dt_record] = p[0, 0, npml:npml + nz, npml:npml + nx]
        p0, p1, p = p1, p, p0

    img = (wfs * wfr).sum(dim=0)  # (nz, nx)
    return img.detach().cpu().numpy().astype(np.float32), None, None


# =========================================================================
# Batched (B = ns) implementations. All plane waves share velocity, zp1, xg,
# zg, zp1; per-batch things are p_ray, xref_1, and seis_obs.
# =========================================================================

def step_24_torch_batch(p, p0, p1, co: TorchFDCoefs):
    """Batched one step. p/p0/p1 shape (B,1,H,W); coefs (H,W) broadcast over B."""
    lap_sum = F.conv2d(p1, co.K_lap)  # (B,1,H-4,W-4); conv2d handles B dim
    p[:, 0, 2:-2, 2:-2] = (
        co.temp1[2:-2, 2:-2] * p1[:, 0, 2:-2, 2:-2]
        - co.temp2[2:-2, 2:-2] * p0[:, 0, 2:-2, 2:-2]
        + co.alpha[2:-2, 2:-2] * lap_sum[:, 0]
    )
    return p


def _build_inject_table_batch(p_rays, xref_arr, dx, dt, nt, nw, source_np, taper_np):
    """Returns (B, nt, nx) float32 injection table."""
    B = len(p_rays)
    nx = taper_np.size
    iix = np.arange(nx, dtype=np.float32)
    tables = np.zeros((B, nt, nx), dtype=np.float32)
    it_arr = np.arange(nt)[:, None]
    for b in range(B):
        delay = np.round(p_rays[b] * (iix * dx - xref_arr[b]) / dt).astype(np.int32)
        itt = it_arr - delay[None, :]
        valid = (itt >= 0) & (itt < nw)
        rows, cols = np.where(valid)
        tables[b, rows, cols] = source_np[itt[rows, cols]] * taper_np[cols]
    return tables


def pw_migrate_batch_torch(v, source, p_rays, xref_arr,
                           zp1_m, xg_m, zg_m, seis_obs_list,
                           dx, dt, nt, npml,
                           taper_grid: int = 40, dt_record: int = 6,
                           device=None, dtype=torch.float32,
                           return_tensor: bool = False):
    """Batched plane-wave RTM. All p share (v, zp1, xg, zg); p_ray, xref_1, seis_obs differ.

    Parameters
    ----------
    p_rays, xref_arr : length-ns arrays
    seis_obs_list : list of length ns, each (nt, ng) float32
    xg_m, zg_m : receiver coords (ng,) — same for all p
    zp1_m : scalar injection depth

    Returns
    -------
    images : (ns, nz, nx) numpy float32 (or torch tensor if return_tensor=True)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    co = build_coefs_torch(v, dx, dt, npml, device, dtype)
    H, W = co.temp1.shape
    nx, nz = co.nx, co.nz
    B = len(p_rays)

    zp1 = int(round(zp1_m / dx)) + npml
    taper_np = make_taper(nx, taper_grid)
    inject_np = _build_inject_table_batch(
        p_rays, xref_arr, dx, dt, nt, source.size,
        source.astype(np.float32), taper_np,
    )
    inject = torch.from_numpy(inject_np).to(device=device, dtype=dtype)  # (B, nt, nx)
    beta_row = co.beta_dt[zp1, npml:npml + nx]  # (nx,)

    igx = (np.round(np.asarray(xg_m) / dx).astype(np.int32)) + npml
    igz = (np.round(np.asarray(zg_m) / dx).astype(np.int32)) + npml
    igx_t = torch.from_numpy(igx.astype(np.int64)).to(device)
    igz_t = torch.from_numpy(igz.astype(np.int64)).to(device)

    # Stack seismograms into (B, nt, ng)
    seis_stack = np.stack([np.asarray(s, dtype=np.float32) for s in seis_obs_list], axis=0)
    seis_obs_t = torch.from_numpy(seis_stack).to(device=device, dtype=dtype)
    beta_recv = co.beta_dt[igz_t, igx_t]  # (ng,)

    n_rec = nt // dt_record + 1
    wfs = torch.zeros((B, n_rec, nz, nx), device=device, dtype=dtype)

    # ---- source-side forward
    p0 = torch.zeros((B, 1, H, W), device=device, dtype=dtype)
    p1 = torch.zeros_like(p0); p = torch.zeros_like(p0)
    surf_z = (igz_t == igz_t[0]).all().item()
    iz_recv = int(igz_t[0].item()) if surf_z else None
    for it in range(nt):
        step_24_torch_batch(p, p0, p1, co)
        p[:, 0, zp1, npml:npml + nx] += beta_row.unsqueeze(0) * inject[:, it, :]
        if it % dt_record == 0:
            wfs[:, it // dt_record] = p[:, 0, npml:npml + nz, npml:npml + nx]
        p0, p1, p = p1, p, p0

    # ---- receiver-side backward; accumulate image on the fly (no wfr storage)
    p0.zero_(); p1.zero_(); p.zero_()
    imgs = torch.zeros((B, nz, nx), device=device, dtype=dtype)
    for it in range(nt - 1, -1, -1):
        step_24_torch_batch(p, p0, p1, co)
        if surf_z:
            p[:, 0, iz_recv, igx_t] += beta_recv.unsqueeze(0) * seis_obs_t[:, it, :]
        else:
            p[:, 0, igz_t, igx_t] += beta_recv.unsqueeze(0) * seis_obs_t[:, it, :]
        if it % dt_record == 0:
            imgs += p[:, 0, npml:npml + nz, npml:npml + nx] * wfs[:, it // dt_record]
        p0, p1, p = p1, p, p0
    if return_tensor:
        return imgs
    return imgs.detach().cpu().numpy().astype(np.float32)


# =========================================================================
# Batched plane-wave wavepath kernel (only computes imgr, since imgs is
# unused by pwmva.py). Halves peak memory vs. storing both pp_store and
# ppb_store.
# =========================================================================

def _pertubation_ic2_batch(qfield, refl_pad, beta_dt, p1):
    """Batched 5-point Laplacian-of-source scattering, in place add to qfield.

    qfield, p1: (B,1,H,W); refl_pad, beta_dt: (B,1,H,W) or broadcastable.
    """
    # Use 3x3 plus-shaped Laplacian conv on p1.
    # K[0,1,0]=1, K[1,0,1]=1, K[1,1]=-4, K[1,2]=1, K[2,1]=1
    K = qfield.new_zeros((1, 1, 3, 3))
    K[0, 0, 0, 1] = 1.0; K[0, 0, 2, 1] = 1.0
    K[0, 0, 1, 0] = 1.0; K[0, 0, 1, 2] = 1.0
    K[0, 0, 1, 1] = -4.0
    lap = F.conv2d(p1, K, padding=1)  # (B,1,H,W) — produces 0 at outermost ring
    qfield[:, 0, 1:-1, 1:-1] += (lap[:, 0, 1:-1, 1:-1]
                                 * refl_pad[:, 0, 1:-1, 1:-1]
                                 * beta_dt[1:-1, 1:-1])


def pw_wavepath_batch_torch(v, source, p_rays, xref_arr,
                            zp1_m, xg_m, zg_m, seis_obs_list, refl_arr,
                            dx, dt, nt, npml,
                            taper_grid: int = 40, dt_record: int = 6,
                            device=None, dtype=torch.float32,
                            return_tensor: bool = False,
                            normalize: bool = True):
    """Batched ``rtm_wavepath`` (only the imgr branch).

    Parameters
    ----------
    refl_arr : (B, nz, nx) virtual reflectivity per plane wave
    Other args : same as pw_migrate_batch_torch.

    Returns
    -------
    imgr : (B, nz, nx) per-plane-wave wavepath kernel; each normalized by max(|.|) when normalize=True.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    co = build_coefs_torch(v, dx, dt, npml, device, dtype)
    H, W = co.temp1.shape
    nx, nz = co.nx, co.nz
    B = len(p_rays)

    zp1 = int(round(zp1_m / dx)) + npml
    taper_np = make_taper(nx, taper_grid)
    inject_np = _build_inject_table_batch(
        p_rays, xref_arr, dx, dt, nt, source.size,
        source.astype(np.float32), taper_np,
    )
    inject = torch.from_numpy(inject_np).to(device=device, dtype=dtype)
    beta_row = co.beta_dt[zp1, npml:npml + nx]

    igx = (np.round(np.asarray(xg_m) / dx).astype(np.int32)) + npml
    igz = (np.round(np.asarray(zg_m) / dx).astype(np.int32)) + npml
    igx_t = torch.from_numpy(igx.astype(np.int64)).to(device)
    igz_t = torch.from_numpy(igz.astype(np.int64)).to(device)
    surf_z = (igz_t == igz_t[0]).all().item()
    iz_recv = int(igz_t[0].item()) if surf_z else None

    seis_stack = np.stack([np.asarray(s, dtype=np.float32) for s in seis_obs_list], axis=0)
    seis_obs_t = torch.from_numpy(seis_stack).to(device=device, dtype=dtype)
    beta_recv = co.beta_dt[igz_t, igx_t]

    # pad reflectivity to (B,1,H,W)
    refl_pad = torch.zeros((B, 1, H, W), device=device, dtype=dtype)
    refl_np = np.stack([np.asarray(r, dtype=np.float32) for r in refl_arr], axis=0)
    refl_pad[:, 0, npml:npml + nz, npml:npml + nx] = torch.from_numpy(refl_np).to(device=device, dtype=dtype)

    n_rec = nt // dt_record + 1
    ppb_store = torch.zeros((B, n_rec, nz, nx), device=device, dtype=dtype)

    # ---- forward: pp (background) + pb (Born), store ppb_store
    pp0 = torch.zeros((B, 1, H, W), device=device, dtype=dtype)
    pp1 = torch.zeros_like(pp0); pp = torch.zeros_like(pp0)
    pb0 = torch.zeros_like(pp0); pb1 = torch.zeros_like(pp0); pb = torch.zeros_like(pp0)
    for it in range(nt):
        step_24_torch_batch(pp, pp0, pp1, co)
        pp[:, 0, zp1, npml:npml + nx] += beta_row.unsqueeze(0) * inject[:, it, :]
        step_24_torch_batch(pb, pb0, pb1, co)
        _pertubation_ic2_batch(pb, refl_pad, co.beta_dt, pp1)
        if it % dt_record == 0:
            ppb_store[:, it // dt_record] = pb[:, 0, npml:npml + nz, npml:npml + nx]
        pp0, pp1, pp = pp1, pp, pp0
        pb0, pb1, pb = pb1, pb, pb0

    # free background forward buffers
    del pp, pp0, pp1, pb, pb0, pb1

    # ---- backward: pq (background) only; accumulate imgr += pq * ppb_store
    pq0 = torch.zeros((B, 1, H, W), device=device, dtype=dtype)
    pq1 = torch.zeros_like(pq0); pq = torch.zeros_like(pq0)
    imgr = torch.zeros((B, nz, nx), device=device, dtype=dtype)
    for it in range(nt - 1, -1, -1):
        step_24_torch_batch(pq, pq0, pq1, co)
        if surf_z:
            pq[:, 0, iz_recv, igx_t] += beta_recv.unsqueeze(0) * seis_obs_t[:, it, :]
        else:
            pq[:, 0, igz_t, igx_t] += beta_recv.unsqueeze(0) * seis_obs_t[:, it, :]
        if it % dt_record == 0:
            imgr += pq[:, 0, npml:npml + nz, npml:npml + nx] * ppb_store[:, it // dt_record]
        pq0, pq1, pq = pq1, pq, pq0

    if normalize:
        # per-batch max normalization (matches Fortran ``normalize`` on imgr)
        mx = imgr.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1e-30)
        imgr = imgr / mx
    if return_tensor:
        return imgr
    return imgr.detach().cpu().numpy().astype(np.float32)
