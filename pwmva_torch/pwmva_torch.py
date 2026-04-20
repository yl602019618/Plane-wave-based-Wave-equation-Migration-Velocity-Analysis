"""GPU-accelerated PW-WEMVA main loop.

Algorithmically identical to ``pwmva.run_pwmva`` but uses the batched torch
kernels in ``fd2d_torch`` for migration and wavepath. Warping (DP) remains on
CPU; image/shift transfer between GPU and CPU is unavoidable but cheap.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
import torch
from scipy.ndimage import gaussian_filter, uniform_filter

from .config import MlayerConfig
from . import io as pio
from . import fd2d_torch as fdt
from .warping import warping_misfit, warping_misfit_parallel


def vel_smooth(v, nz_win: int, nx_win: int, niter: int = 3):
    s = 1.0 / v.astype(np.float32)
    for _ in range(niter):
        s = uniform_filter(s, size=(nz_win, nx_win), mode="nearest")
    return (1.0 / s).astype(np.float32)


@dataclass
class InvState:
    v: np.ndarray
    iter: int
    misfit: float
    misfit_history: list


def _apply_masks(image, shift_f, v, p_arr, top_mute):
    """In-place top mute + per-trace velocity-cone mask (matches numpy version)."""
    image[:top_mute, :, :] = 0.0
    if shift_f is not None:
        shift_f[:top_mute, :, :] = 0.0
    nz, nx, ns = image.shape
    slow = 1.0 / v
    for k in range(ns):
        pray = abs(p_arr[k]) + 5e-5
        # find first depth where pray >= slow[iz, ix] for each ix
        # vectorized: along z dim, find first True per column
        cond = pray >= slow  # (nz, nx) bool
        # Mask everything from that depth down per column
        first = np.argmax(cond, axis=0)  # (nx,)
        any_hit = cond.any(axis=0)
        for ix in range(nx):
            if any_hit[ix]:
                image[first[ix]:, ix, k] = 0.0
                if shift_f is not None:
                    shift_f[first[ix]:, ix, k] = 0.0


def _mig_and_shift_gpu(v, cfg, source, p_arr, coord, cpgs, device):
    """Batched 41-p migration + warping. Returns (shift_f, image, misfit)."""
    zp1 = float(coord["zp1"][0])
    xg = coord["xg"][0]; zg = coord["zg"][0]

    imgs = fdt.pw_migrate_batch_torch(
        v, source,
        p_rays=p_arr.tolist(), xref_arr=coord["xref_1"].tolist(),
        zp1_m=zp1, xg_m=xg, zg_m=zg,
        seis_obs_list=cpgs,
        dx=cfg.dx, dt=cfg.dt, nt=cfg.nt, npml=cfg.npml,
        taper_grid=40, dt_record=6, device=device, return_tensor=True,
    )  # (ns, nz, nx) tensor on GPU

    # -dz derivative (4th order) along z axis (axis=1)
    dz = torch.zeros_like(imgs)
    dz[:, 2:-2, :] = (-imgs[:, 4:, :] + 8 * imgs[:, 3:-1, :]
                      - 8 * imgs[:, 1:-3, :] + imgs[:, :-4, :]) / 12.0
    image_gpu = -dz
    image = image_gpu.permute(1, 2, 0).contiguous().detach().cpu().numpy()  # (nz,nx,ns)
    del imgs, dz, image_gpu
    torch.cuda.empty_cache()

    _apply_masks(image, None, v, p_arr, cfg.top_mute)

    shift, _ = warping_misfit_parallel(image, cfg.pilot0, lagz=cfg.lagz, b=6)
    shift_f = shift.astype(np.float32)
    _apply_masks(image, shift_f, v, p_arr, cfg.top_mute)
    misfit = float(np.sum(shift_f ** 2))
    return shift_f, image, misfit


def _gradient_gpu(v, shift_f, image, cfg, source, p_arr, coord, cpgs,
                  device, grad_sigma=(2, 20), shift_sigma=(5, 20)):
    """Batched wavepath gradient. Returns (nz, nx) numpy slowness gradient."""
    ns = cfg.ns
    refl = np.zeros_like(shift_f)
    for k in range(ns):
        sm = gaussian_filter(shift_f[:, :, k], sigma=shift_sigma)
        col = image[:, :, k]
        env = np.sqrt(gaussian_filter(col ** 2, sigma=(15, 0)))
        env[env < 1e-6] = 1.0
        refl[:, :, k] = sm * (col / env)
    num = np.array([np.count_nonzero(refl[:, :, k]) for k in range(ns)], dtype=np.float32)

    v_sm = vel_smooth(v, 11, 21, 3)

    # Build batched wavepath inputs: skip pilot
    ks = [k for k in range(ns) if k != cfg.pilot0]
    refl_list = [refl[:, :, k] for k in ks]
    p_rays_sub = [float(p_arr[k]) for k in ks]
    xref_sub = [float(coord["xref_1"][k]) for k in ks]
    cpgs_sub = [cpgs[k] for k in ks]

    zp1 = float(coord["zp1"][0])
    xg = coord["xg"][0]; zg = coord["zg"][0]

    imgr = fdt.pw_wavepath_batch_torch(
        v_sm, source, p_rays=p_rays_sub, xref_arr=xref_sub,
        zp1_m=zp1, xg_m=xg, zg_m=zg,
        seis_obs_list=cpgs_sub, refl_arr=refl_list,
        dx=cfg.dx, dt=cfg.dt, nt=cfg.nt, npml=cfg.npml,
        taper_grid=40, dt_record=6, device=device,
        return_tensor=True, normalize=True,
    )  # (B=ns-1, nz, nx) tensor

    # weighted sum: skip if max=0 (already normalized to 1 unless all-zero refl)
    weights = torch.from_numpy(np.array([num[k] for k in ks], dtype=np.float32)).to(device)
    grad = (imgr * weights[:, None, None]).sum(dim=0)
    grad_np = grad.detach().cpu().numpy().astype(np.float32)
    del imgr, grad
    torch.cuda.empty_cache()

    grad_np[:20, :] = 0.0
    grad_np = gaussian_filter(grad_np, sigma=grad_sigma).astype(np.float32)
    return grad_np


def run_pwmva_gpu(cfg: MlayerConfig, nit: int = 5, outdir: Path = None,
                  max_backtrack: int = 4, f1_init: float = 0.01,
                  grad_sigma=(2, 20), shift_sigma=(5, 20),
                  v_init_path: Path = None,
                  faithful: bool = False, f_floor: float = 1e-7,
                  v_smooth_every: int = 0, v_smooth_sigma=(1, 17),
                  device=None, log=print) -> InvState:
    """GPU version of run_pwmva. Same algorithm + outputs as the numpy version."""
    outdir = Path(outdir) if outdir else Path("out/m5_torch")
    outdir.mkdir(parents=True, exist_ok=True)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"  device = {device}")

    source = pio.read_source(cfg.path("source_file"))
    p_arr = pio.read_p(cfg.path("p_file"))
    coord = pio.read_coord_pw(cfg.path("coord_file"), cfg.ns, cfg.ng)

    log("Loading all CPGs into memory...")
    cpgs = [
        pio.read_bin_2d(cfg.path("cpg_dir") / f"cpg_{k+1}.bin", cfg.nt, cfg.ng).astype(np.float32)
        for k in range(cfg.ns)
    ]
    log(f"  cached {cfg.ns} CPGs, {cpgs[0].nbytes * cfg.ns / 1e6:.0f} MB")

    vpath = Path(v_init_path) if v_init_path else cfg.path("vel_init_file")
    v = pio.read_bin_2d(vpath, cfg.nz, cfg.nx).astype(np.float32).copy()
    log(f"  init v from {vpath}")
    history = []

    for it in range(1, nit + 1):
        tstart = time.time()
        log(f"\n=== Iteration {it}/{nit} ===")

        t0 = time.time()
        shift, image, misfit_curr = _mig_and_shift_gpu(v, cfg, source, p_arr, coord, cpgs, device)
        log(f"  [mig+warp] {time.time()-t0:.1f}s  misfit = {misfit_curr:.3e}")

        t0 = time.time()
        grad = _gradient_gpu(v, shift, image, cfg, source, p_arr, coord, cpgs,
                             device, grad_sigma=grad_sigma, shift_sigma=shift_sigma)
        log(f"  [wavepath] {time.time()-t0:.1f}s  |grad| max/mean = "
            f"{np.abs(grad).max():.2e}/{np.abs(grad).mean():.2e}")

        slow = 1.0 / v
        alpha_tot = slow.max() / (np.abs(grad).mean() + 1e-30)

        def _try_f(fval):
            slow_try = slow - alpha_tot * fval * grad
            slow_try = np.clip(slow_try, 1.0 / cfg.vmax, 1.0 / cfg.vmin)
            v_try = (1.0 / slow_try).astype(np.float32)
            t0_ = time.time()
            _, _, m_try = _mig_and_shift_gpu(v_try, cfg, source, p_arr, coord, cpgs, device)
            log(f"    [LS try f={fval:.2e}] {time.time()-t0_:.1f}s misfit_try={m_try:.3e}")
            return v_try, m_try

        if faithful:
            v1, m1 = _try_f(f1_init)
            if m1 < misfit_curr:
                v2, m2 = _try_f(f1_init * 2.0)
                if m2 < m1:
                    v, misfit_curr = v2, m2
                else:
                    v, misfit_curr = v1, m1
            else:
                f = f1_init / 2.0
                v_best, m_best = v1, m1
                while f > f_floor:
                    vt, mt = _try_f(f)
                    if mt < misfit_curr:
                        v_best, m_best = vt, mt
                        break
                    f /= 2.0
                if m_best < misfit_curr:
                    v, misfit_curr = v_best, m_best
                else:
                    log("    line search failed, keeping current model")
        else:
            f = f1_init
            accepted = False
            for bt in range(max_backtrack + 1):
                v_try, misfit_try = _try_f(f)
                if misfit_try < misfit_curr:
                    accepted = True
                    v = v_try
                    misfit_curr = misfit_try
                    break
                f *= 0.5
            if not accepted:
                log("    line search failed, keeping current model")

        if v_smooth_every > 0 and (it % v_smooth_every == 1):
            v = vel_smooth(v, 1, 51, 3)
            v = np.clip(v, cfg.vmin, cfg.vmax)
            log(f"    [v-smooth] moving-avg(1,51)x3 on slowness")

        history.append(misfit_curr)
        v.astype(np.float32).T.ravel().tofile(outdir / f"velinv_{it}.bin")
        np.save(outdir / f"grad_{it}.npy", grad)
        log(f"  saved velinv_{it}.bin   total iter time = {time.time()-tstart:.1f}s")

    return InvState(v=v, iter=nit, misfit=history[-1] if history else 0.0,
                    misfit_history=history)
