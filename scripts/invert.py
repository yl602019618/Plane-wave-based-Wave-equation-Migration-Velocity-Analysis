"""T4: GPU PW-WEMVA inversion. Drop-in replacement for scripts/m5_invert.py."""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pwmva_torch.config import MlayerConfig
from pwmva_torch import io as pio
from pwmva_torch.pwmva_torch import run_pwmva_gpu

ap = argparse.ArgumentParser()
ap.add_argument("--nit", type=int, default=3)
ap.add_argument("--f1", type=float, default=0.01)
ap.add_argument("--tag", type=str, default="t4_torch")
ap.add_argument("--grad-sz", type=float, default=2.0)
ap.add_argument("--grad-sx", type=float, default=20.0)
ap.add_argument("--shift-sz", type=float, default=5.0)
ap.add_argument("--shift-sx", type=float, default=20.0)
ap.add_argument("--max-bt", type=int, default=4)
ap.add_argument("--faithful", action="store_true")
ap.add_argument("--vsmooth-every", type=int, default=0)
ap.add_argument("--gpu", type=int, default=0)
args = ap.parse_args()

cfg = MlayerConfig()
OUTDIR = ROOT / "out" / args.tag
FIGDIR = ROOT / "figs" / args.tag
OUTDIR.mkdir(parents=True, exist_ok=True)
FIGDIR.mkdir(parents=True, exist_ok=True)

device = torch.device(f"cuda:{args.gpu}")
print(f"Using {device}: {torch.cuda.get_device_name(args.gpu)}")

t0 = time.time()
state = run_pwmva_gpu(
    cfg, nit=args.nit, outdir=OUTDIR,
    f1_init=args.f1, max_backtrack=args.max_bt,
    grad_sigma=(args.grad_sz, args.grad_sx),
    shift_sigma=(args.shift_sz, args.shift_sx),
    faithful=args.faithful,
    v_smooth_every=(3 if args.faithful and args.vsmooth_every == 0 else args.vsmooth_every),
    device=device,
)
print(f"\n>>> Total: {time.time()-t0:.1f}s; final misfit = {state.misfit:.3e}")
print(f"    history = {state.misfit_history}")

v_true = pio.read_bin_2d(cfg.path("vel_true_file"), cfg.nz, cfg.nx)
v_init = pio.read_bin_2d(cfg.path("vel_init_file"), cfg.nz, cfg.nx)
ext_km = [0, cfg.nx * cfg.dx / 1000, cfg.nz * cfg.dz / 1000, 0]

fig, axes = plt.subplots(2, 2, figsize=(12, 6), constrained_layout=True)
for ax, v, ttl in zip(axes.flat,
                      [v_true, v_init, state.v, state.v - v_init],
                      ["True", "Initial", f"GPU-Inverted iter={args.nit}", "Δv"]):
    if ttl.startswith("Δ"):
        c = max(abs(v.min()), abs(v.max()))
        im = ax.imshow(v, extent=ext_km, aspect="auto", cmap="seismic", vmin=-c, vmax=c)
    else:
        im = ax.imshow(v, extent=ext_km, aspect="auto", cmap="jet", vmin=1500, vmax=1900)
    ax.set_title(ttl); ax.set_xlabel("x (km)"); ax.set_ylabel("z (km)")
    plt.colorbar(im, ax=ax, shrink=0.8)
fig.savefig(FIGDIR / "velocity_compare.png", dpi=120); plt.close(fig)

fig, ax = plt.subplots(figsize=(5, 4.5), constrained_layout=True)
z_axis = np.arange(cfg.nz) * cfg.dz
ix = cfg.nx // 2
ax.plot(v_true[:, ix], z_axis, "k-", label="true", lw=2)
ax.plot(v_init[:, ix], z_axis, "k--", label="init")
ax.plot(state.v[:, ix], z_axis, "r-", label=f"inv iter={args.nit}")
ax.invert_yaxis(); ax.set_xlabel("v (m/s)"); ax.set_ylabel("z (m)")
ax.legend(); ax.grid(True); ax.set_title(f"v profile @ x={ix*cfg.dx} m")
fig.savefig(FIGDIR / "profile_center.png", dpi=120); plt.close(fig)

print(f"\nFigures in {FIGDIR}:")
for f in sorted(FIGDIR.glob("*.png")):
    print(" -", f.relative_to(ROOT))
