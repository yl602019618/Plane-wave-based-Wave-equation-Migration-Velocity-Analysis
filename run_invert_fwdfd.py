"""Invert using CPGs produced by forward_fd/ (Python-generated synthetic data).

Same best-A inversion algorithm as run_reconstruction.py, but reads the
observed CPG from forward_fd/out/cpg/ instead of the shipped Fortran CPG
shipped under data/cpg/.

Example:
    python run_invert_fwdfd.py --nit 10 --gpu 0
"""
from __future__ import annotations
import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from pwmva_torch.config import MlayerConfig
from pwmva_torch import io as pio
from pwmva_torch.pwmva_torch import run_pwmva_gpu


FWDFD_CPG = ROOT / "forward_fd" / "out" / "cpg"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--nit", type=int, default=10)
    ap.add_argument("--f1", type=float, default=0.01)
    ap.add_argument("--max-bt", type=int, default=15)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--tag", type=str, default="fwdfd_A")
    ap.add_argument("--cpg-dir", type=str, default=str(FWDFD_CPG),
                    help=f"directory of cpg_{{1..41}}.bin (default {FWDFD_CPG})")
    args = ap.parse_args()

    cpg_dir = Path(args.cpg_dir).resolve()
    n_cpg = len(list(cpg_dir.glob("cpg_*.bin")))
    if n_cpg < 41:
        print(f"ERROR: {cpg_dir} contains {n_cpg} cpg files, expected 41")
        sys.exit(1)
    print(f"Observation CPG: {cpg_dir} ({n_cpg} files)")

    # override cpg_dir via absolute path (Path / absolute gives absolute)
    cfg_base = MlayerConfig()
    cfg = replace(cfg_base, cpg_dir=str(cpg_dir))

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    device = torch.device(f"cuda:{args.gpu}")
    print(f"Device: {device} ({torch.cuda.get_device_name(args.gpu)})")

    OUT = ROOT / "out" / args.tag
    FIG = ROOT / "figs" / args.tag
    OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)

    print(f"Config A: faithful LS, f1={args.f1}, max_bt={args.max_bt}, "
          f"v-smooth every 3 iters (1x51 moving-avg on slowness x3)")

    t0 = time.time()
    state = run_pwmva_gpu(
        cfg, nit=args.nit, outdir=OUT,
        f1_init=args.f1, max_backtrack=args.max_bt,
        grad_sigma=(2.0, 20.0), shift_sigma=(5.0, 20.0),
        faithful=True, v_smooth_every=3,
        device=device,
    )
    print(f"\n>>> total {time.time()-t0:.0f}s  final misfit {state.misfit:.3e}")
    print(f"    history: {state.misfit_history}")

    v_true = pio.read_bin_2d(cfg.path("vel_true_file"), cfg.nz, cfg.nx)
    v_init = pio.read_bin_2d(cfg.path("vel_init_file"), cfg.nz, cfg.nx)
    ext_km = [0, cfg.nx*cfg.dx/1000, cfg.nz*cfg.dz/1000, 0]
    v_final = state.v
    rms = np.sqrt(((v_final - v_true) ** 2).mean())
    rms_init = np.sqrt(((v_init - v_true) ** 2).mean())
    print(f"\n    rms(v_inv - v_true)  = {rms:.2f} m/s")
    print(f"    rms(v_init - v_true) = {rms_init:.2f} m/s")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), constrained_layout=True)
    for ax, v, title in zip(
        axes, [v_true, v_init, v_final],
        ["True", "Initial (1500)", f"Inverted iter={args.nit} rms={rms:.1f}"]):
        im = ax.imshow(v, extent=ext_km, aspect="auto", cmap="jet",
                       vmin=1500, vmax=1900)
        ax.set_title(title); ax.set_xlabel("x (km)"); ax.set_ylabel("z (km)")
    plt.colorbar(im, ax=axes[-1], label="m/s")
    fig.suptitle(f"inversion with forward_fd-generated CPG ({args.tag})")
    fig.savefig(FIG / "velocity_compare.png", dpi=130); plt.close(fig)

    ix = cfg.nx // 2; z = np.arange(cfg.nz)*cfg.dz
    fig, ax = plt.subplots(figsize=(5, 5), constrained_layout=True)
    ax.plot(v_true[:, ix], z, "k-", lw=2, label="true")
    ax.plot(v_init[:, ix], z, "k--", label="init")
    ax.plot(v_final[:, ix], z, "r-", label=f"inv  rms={rms:.1f}")
    ax.invert_yaxis(); ax.set_xlabel("v (m/s)"); ax.set_ylabel("z (m)")
    ax.legend(); ax.grid(True); ax.set_title(f"v profile @ x={ix*cfg.dx:.0f} m")
    fig.savefig(FIG / "profile_center.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 3), constrained_layout=True)
    ax.plot(range(1, len(state.misfit_history)+1), state.misfit_history, "o-")
    ax.set_yscale("log"); ax.grid(True)
    ax.set_xlabel("iter"); ax.set_ylabel("misfit Σshift²")
    fig.savefig(FIG / "misfit_history.png", dpi=130); plt.close(fig)

    print(f"\nfigures: {FIG}/  velinv: {OUT}/")


if __name__ == "__main__":
    main()
