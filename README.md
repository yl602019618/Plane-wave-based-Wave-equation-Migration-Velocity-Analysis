# Plane-wave Wave-equation Migration Velocity Analysis (PW-WEMVA)

End-to-end PyTorch-GPU reproduction of Bowen Guo (2017, KAUST) plane-wave
WEMVA on the `mlayer` synthetic. Covers:

1. **Data generation** (`forward_fd/`) — Python FD forward modeling of 41
   plane-wave common-image gathers (CPG) matching the shipped Fortran
   reference (NZC = 0.9247 avg, corr > 0.79 at every p).
2. **Inversion** (`pwmva_torch/`) — batched CUDA FD migration +
   wavepath kernel + Hale-2013 dynamic image warping + Fortran-faithful
   line search. Reaches rms(v − true) = **141.28 m/s** in 8 iterations
   (init 155.9 m/s, 1500 m/s constant).

## Results snapshot

| setup | min rms(v − true) | best iter |
|---|---|---|
| shipped Fortran CPG + our inversion (A) | 141.91 | 13 |
| **`forward_fd` CPG + our inversion (A)** | **141.28** | **8** |

Figures: `figs/fwdfd_A/compare_{rms,velocity,profile}.png`.

## Repo layout

```
pwmva_best/
├── run_reconstruction.py       # invert using shipped CPG (data/cpg/)
├── run_invert_fwdfd.py         # invert using forward_fd CPG
├── pwmva_torch/                # GPU inversion library
│   ├── config.py, io.py
│   ├── fd2d.py  fd2d_torch.py  # numba ref + torch batched CUDA FD
│   ├── warping.py              # Hale 2013 dynamic image warping
│   └── pwmva_torch.py          # main inversion loop
├── forward_fd/                 # Python CPG data generator (matches Fortran)
│   ├── pwmva_forward/          # fd2d.py, source.py, io.py
│   ├── scripts/
│   │   ├── generate_data.py    # 41-shot CPG generation
│   │   └── plot_results.py     # validation against shipped
│   ├── out/cpg/                # generated cpg_{1..41}.bin (gitignored)
│   └── docs/method.md          # free-surface derivation
├── scripts/
│   ├── invert.py               # flexible CLI (all hyperparams exposed)
│   └── diagnose_cpg.py         # compare two CPG directories
└── data/                       # model + acquisition (~190 MB)
    ├── model/{vel,velh,p,coord_pw}.*
    ├── source.bin              # 40 Hz Ricker
    └── cpg/cpg_{1..41}.bin     # shipped Fortran reference
```

## Quick start

```bash
conda create -n pwmva python=3.11
conda activate pwmva
pip install torch numpy scipy numba matplotlib
```

### End-to-end pipeline

```bash
# 1. regenerate CPG from scratch (optional; takes ~15 min CPU, 41 shots)
python forward_fd/scripts/generate_data.py
python forward_fd/scripts/plot_results.py      # NZC report + validation figs

# 2. diagnose: confirm generated CPG matches shipped (should see corr > 0.8)
python scripts/diagnose_cpg.py

# 3. invert using generated CPG  (best config A)
python run_invert_fwdfd.py --nit 10 --gpu 0

# (alternative) invert using shipped Fortran CPG
python run_reconstruction.py --nit 15 --gpu 0
```

Outputs land in `out/<tag>/velinv_{1..N}.bin` and `figs/<tag>/`.

## Algorithm principles

### Data generation (`forward_fd`)

For each plane-wave slope p:
- Build a layered staggered-grid 2-D acoustic FD with **free-surface at
  z = 0** (Dirichlet mirror, matches Fortran `a2d_pw1_mod` with `IsFS=true`)
- Inject Ricker-40 source at `z_p1 = 1 cell below FS`, each x-column delayed
  by `Δt = p · (x − x_ref)`, amplitude tapered with a 40-cell Hann edge
- Propagate `nt=3000` steps at `dt=6e-4 s`, `npml=100`
- Record at 401 receivers spaced 5 m, z = 0
- **CPG = α · (FD(v_true) − FD(v_init))** — the scaled residual wavefield
  (linearized reflection model). α ≈ 0.17–0.26 per shot.
- Store column-major (Fortran convention) so `pwmva_torch.io` reads
  identically.

### Inversion (`pwmva_torch`, best "A" configuration)

Loop `iter = 1..N`:

1. **Migrate** all 41 CPGs in one batched GPU tensor → `image(z, x, p)`;
   take −∂z (4-th order) of pressure stack.
2. **Mask**: top-mute 30 samples; angle-edge taper `maskimage(eps=30)`;
   Snell cutoff `|p| + 5e-5 ≥ 1/v(z,x)` → below is zeroed.
3. **Warp** each p against pilot (p=0) via Hale 2013 DP with strain bound;
   total misfit = Σ shift².
4. **Wavepath kernel** — smooth shift (σ = (5, 20)) · AGC(image) → `refl`;
   back-propagate through `vel_smooth(v, 11, 21, 3)` slowness-averaged
   background; accumulate across non-pilot p weighted by active-cell count;
   final Gaussian smooth σ = (2, 20).
5. **Line search (Fortran faithful)**
   - `α_tot = max(1/v) / mean(|grad|)`
   - try `f₁ = 0.01`; if misfit drops, also try `f₂ = 2·f₁` and keep better
   - else halve `f₁` down to 1 × 10⁻⁷ until any improvement
6. **Every 3 iters**: `v ← vel_smooth(v, 1, 51, 3)` (moving-average box
   1 × 51 on slowness, 3 passes).

Runtime: ≈ 60 s / iter on RTX 4090 (faithful mode does ~3 migration passes).
Full 10-iter run: ~15 min.

### Fortran faithfulness checklist

| item | Fortran | here |
|---|---|---|
| `NPML` | 100 | 100 |
| shift smoothing σ | (5, 20) | (5, 20) |
| gradient smoothing σ | (2, 20) | (2, 20) |
| v pre-wavepath smoothing | `vel_smooth(v,11,21,3)` | same |
| every-3-iter v smoothing | `vel_smooth(v,1,51,3)` | same |
| p-mask cutoff | `|p|+5e-5 ≥ 1/v` | same |
| line search extension | try `2f₁` | same |
| line search backtrack | halve until `f<1e-7` | same |

## Benchmark

From 1500 m/s constant init (rms = 155.90 m/s):

| configuration | best rms | best iter | notes |
|---|---|---|---|
| baseline (npml=40, max-bt=4) | 143.32 | 7 | not faithful |
| f₁ = 0.01 faithful (A) | 141.91 | 13 | shipped CPG |
| f₁ = 0.03 faithful | 142.61 | 12 | |
| f₁ = 0.05 faithful | 142.56 | 7 | |
| v-smooth every 6 iters | 143.68 | 5 | |
| **A + `forward_fd` CPG** | **141.28** | **8** | **this repo** |

Systematic limitations (algorithmic, not tunable):
- central lens peaks ~1720 m/s (true 1800) — under by ~80 m/s
- deep 1900 m/s layer cannot be recovered (p-mask screens it)
- rms floor ~141 m/s on this geometry / source band

## Reference

Guo, B. (2017). *Plane-wave wave-equation migration velocity analysis*,
KAUST PhD dissertation.
