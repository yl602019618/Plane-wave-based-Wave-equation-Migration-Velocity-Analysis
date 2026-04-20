# pwmva_best — plane-wave WEMVA velocity reconstruction (best configuration)

PyTorch-GPU implementation of plane-wave wave-equation migration velocity
analysis (PW-WEMVA, Guo 2017), tuned to the best configuration found in our
benchmark (rms(v - true) = **141.91 m/s** starting from a 1500 m/s constant
init, against the `mlayer` synthetic target).

## What's inside

```
pwmva_best/
├── run_reconstruction.py     # main driver — runs the best (A) config end-to-end
├── pwmva_torch/              # GPU inversion library
│   ├── config.py             # MlayerConfig dataclass (paths + hyperparams)
│   ├── io.py                 # Fortran col-major binary + coord_pw readers
│   ├── fd2d.py               # numba reference FD (cross-check only)
│   ├── fd2d_torch.py         # batched CUDA FD: migration + wavepath
│   ├── warping.py            # Hale 2013 dynamic image warping
│   └── pwmva_torch.py        # main inversion loop
├── scripts/
│   └── invert.py             # flexible CLI (exposes all hyperparameters)
└── data/                     # required input data (~190 MB)
    ├── model/                # velocity models, p values, acquisition geometry
    ├── source.bin            # 40 Hz Ricker wavelet
    └── cpg/cpg_{1..41}.bin   # common plane-wave gathers (observed)
```

## Requirements

- Python 3.8+
- CUDA-enabled GPU (tested on RTX 4090)
- `torch >= 2.0`, `numpy`, `scipy`, `numba`, `matplotlib`

```bash
conda create -n pwmva python=3.11
conda activate pwmva
pip install torch numpy scipy numba matplotlib
```

## Quick start

```bash
cd pwmva_best
python run_reconstruction.py
```

Defaults reproduce the **best (A) configuration**:

| parameter | value | rationale |
|---|---|---|
| iterations | 15 | converges by iter 12-13 |
| `f1_init` | 0.01 | conservative initial step |
| line search | Fortran "faithful" | try `f1`, also `2·f1`; else halve down to 1e-7 |
| `max_backtrack` | 15 | deep backtrack reaches otherwise-missed updates |
| v smoothing | every 3 iters | moving-avg box 1×51 on slowness, 3 passes (matches Fortran `vel_smooth(v,1,51,3)`) |
| shift smoothing | `σ = (5, 20)` | Gaussian on each p before wavepath |
| gradient smoothing | `σ = (2, 20)` | Gaussian on the final stacked kernel |
| p-mask | `|p| + 5e-5 >= 1/v(z,x)` | Snell cutoff; matches Fortran |
| npml | 100 | matches Fortran `parfile_pwmva_warp.sh` |

Outputs:
- `out/best_A/velinv_{1..15}.bin` — velocity at each iter (Fortran col-major `(nx, nz)`)
- `figs/best_A/velocity_compare.png`, `profile_center.png`, `misfit_history.png`

### CLI options

```bash
python run_reconstruction.py --nit 20 --f1 0.01 --gpu 0 --tag myrun
```

Full flexible runner (all hyperparameters exposed):
```bash
python scripts/invert.py --nit 15 --f1 0.01 --faithful --max-bt 15 \
       --grad-sz 2 --grad-sx 20 --shift-sz 5 --shift-sx 20 \
       --vsmooth-every 3 --gpu 0 --tag custom
```

## Runtime

- 4090 GPU, 41 plane waves batched, ~60s/iter (faithful mode ≈ 3 migration passes)
- Full 15-iter run: **~15 minutes**

## Algorithm outline (one iteration)

1. **Migrate** all 41 plane-wave CPGs with current v → image(z, x, p)
2. **Apply masks**: top mute (30 samples), angle-edge taper `maskimage(eps=30)`,
   Snell cutoff on `|p| + 5e-5 ≥ 1/v`
3. **Warp** each p against pilot (p=0) via Hale 2013 DP; misfit = Σshift²
4. **Wavepath kernel**: smooth shift + AGC(image) → `refl`; back-propagate through
   smoothed v; accumulate across non-pilot p weighted by active-cell count
5. **Line search (faithful)**:
   - `α_tot = max(1/v) / mean(|grad|)`
   - try `f1`; if misfit drops, also try `2·f1` and keep better
   - else halve `f1` down to 1e-7 until improvement
6. Every 3 iters: smooth v via moving-average(1×51) ×3 on slowness

## Benchmark results

Starting from init = 1500 m/s constant:

| configuration | final rms (m/s) | best iter |
|---|---|---|
| **A: f1=0.01 faithful** | **141.91** | 13 |
| B: f1=0.03 faithful | 142.61 | 12 |
| C: f1=0.05 faithful | 142.56 | 7 |
| D: v-smooth every 6 | 143.68 | 5 |
| baseline: no faithful LS, npml=40 | 143.32 | 7 |

Systematic limitations (across all configurations — algorithmic, not tunable):
- central lens peaks at ~1720 m/s (true 1800), i.e. ~80 m/s under-estimated
- first and second layers ~1600/1720 (true 1700/1800)
- deep 1900 m/s layer cannot be recovered (p-mask screens it out)

## Reference

Guo, B. (2017). *Plane-wave wave-equation migration velocity analysis*,
KAUST dissertation. See `pwmva_package/reference/` in the parent project
for the full PDF.
