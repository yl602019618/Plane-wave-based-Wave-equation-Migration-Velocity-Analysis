"""PW-WEMVA velocity reconstruction — best (A) configuration.

Runs the plane-wave wave-equation MVA inversion with the parameters that
reached the lowest rms(v - true) = 141.91 m/s in our benchmark.

Defaults:
    - faithful Fortran line search (try f1 then f2=2*f1, else halve to 1e-7)
    - f1_init = 0.01
    - every-3-iter velocity smoothing on slowness, moving-avg box 1x51, 3 iters
    - 15 iterations on a single CUDA GPU

Usage:
    python run_reconstruction.py                # defaults
    python run_reconstruction.py --nit 20 --gpu 1
"""
from __future__ import annotations
import argparse
import sys
import time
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


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--nit", type=int, default=15, help="iterations (default 15)")
    ap.add_argument("--f1", type=float, default=0.01, help="initial step (default 0.01)")
    ap.add_argument("--max-bt", type=int, default=15, help="max backtracks (default 15)")
    ap.add_argument("--gpu", type=int, default=0, help="CUDA device index")
    ap.add_argument("--tag", type=str, default="best_A", help="output tag")
    ap.add_argument("--outdir", type=str, default=None,
                    help="output base; default ./out/<tag>")
    args = ap.parse_args()

    cfg = MlayerConfig()
    out_base = Path(args.outdir) if args.outdir else ROOT / "out"
    OUT = out_base / args.tag
    FIG = ROOT / "figs" / args.tag
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available — this inversion requires a GPU")
    device = torch.device(f"cuda:{args.gpu}")
    print(f"Device: {device} ({torch.cuda.get_device_name(args.gpu)})")
    print(f"Config A: faithful LS, f1={args.f1}, max_bt={args.max_bt}, "
          f"v-smooth every 3 iters (moving-avg 1x51, 3x on slowness)")

    t0 = time.time()
    state = run_pwmva_gpu(
        cfg, nit=args.nit, outdir=OUT,
        f1_init=args.f1, max_backtrack=args.max_bt,
        grad_sigma=(2.0, 20.0),
        shift_sigma=(5.0, 20.0),
        faithful=True,
        v_smooth_every=3,
        device=device,
    )
    print(f"\n>>> total {time.time()-t0:.0f}s  final misfit {state.misfit:.3e}")
    print(f"    misfit history: {state.misfit_history}")

    # figures
    v_true = pio.read_bin_2d(cfg.path("vel_true_file"), cfg.nz, cfg.nx)
    v_init = pio.read_bin_2d(cfg.path("vel_init_file"), cfg.nz, cfg.nx)
    ext_km = [0, cfg.nx * cfg.dx / 1000, cfg.nz * cfg.dz / 1000, 0]
    v_final = state.v

    rms = np.sqrt(((v_final - v_true) ** 2).mean())
    print(f"\n    rms(v_inv - v_true) = {rms:.2f} m/s")
    print(f"    rms(v_init - v_true) = {np.sqrt(((v_init - v_true) ** 2).mean()):.2f}")

    # velocity comparison
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), constrained_layout=True)
    for ax, v, title in zip(
        axes, [v_true, v_init, v_final],
        ["True", "Initial (1500 m/s)", f"Inverted (iter={args.nit})"],
    ):
        im = ax.imshow(v, extent=ext_km, aspect="auto", cmap="jet",
                       vmin=1500, vmax=1900)
        ax.set_title(title); ax.set_xlabel("x (km)"); ax.set_ylabel("z (km)")
    plt.colorbar(im, ax=axes[-1], label="m/s")
    fig.savefig(FIG / "velocity_compare.png", dpi=130); plt.close(fig)

    # central profile
    ix = cfg.nx // 2
    z = np.arange(cfg.nz) * cfg.dz
    fig, ax = plt.subplots(figsize=(5, 5), constrained_layout=True)
    ax.plot(v_true[:, ix], z, "k-", lw=2, label="true")
    ax.plot(v_init[:, ix], z, "k--", label="init")
    ax.plot(v_final[:, ix], z, "r-", label=f"inv (rms={rms:.1f})")
    ax.invert_yaxis(); ax.set_xlabel("v (m/s)"); ax.set_ylabel("z (m)")
    ax.legend(); ax.grid(True); ax.set_title(f"v profile @ x={ix*cfg.dx:.0f} m")
    fig.savefig(FIG / "profile_center.png", dpi=130); plt.close(fig)

    # misfit history
    fig, ax = plt.subplots(figsize=(5, 3), constrained_layout=True)
    ax.plot(range(1, len(state.misfit_history) + 1), state.misfit_history, "o-")
    ax.set_yscale("log"); ax.grid(True)
    ax.set_xlabel("iteration"); ax.set_ylabel("misfit Σshift²")
    fig.savefig(FIG / "misfit_history.png", dpi=130); plt.close(fig)

    print(f"\nfigures saved to {FIG}/")
    for p in sorted(FIG.glob("*.png")):
        print("  -", p.relative_to(ROOT))
    print(f"velocity models saved to {OUT}/")


if __name__ == "__main__":
    main()
