"""对比 shipped CPG (data/cpg/) vs forward_fd 生成的 CPG (forward_fd/out/cpg/).

检查: 振幅/极性/首至时间/频带.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pwmva_torch.config import MlayerConfig
from pwmva_torch import io as pio

cfg = MlayerConfig()
FIG = ROOT / "figs" / "diag_cpg"; FIG.mkdir(parents=True, exist_ok=True)

SHIP = cfg.path("cpg_dir")
GEN = ROOT / "forward_fd" / "out" / "cpg"

ks = [0, 10, 20, 30, 40]  # file index k+1
nt, ng, dt = cfg.nt, cfg.ng, cfg.dt
t = np.arange(nt) * dt

print(f"{'k':>3} {'ship_std':>10} {'gen_std':>10} {'ratio':>8} "
      f"{'corr':>6} {'sign':>4} {'t_1st_ship':>10} {'t_1st_gen':>10}")
stats = []
for k in ks:
    s = pio.read_bin_2d(SHIP / f"cpg_{k+1}.bin", nt, ng)
    g = pio.read_bin_2d(GEN / f"cpg_{k+1}.bin", nt, ng)
    ss = s.std(); gs = g.std()
    corr = (s * g).sum() / (np.sqrt((s**2).sum() * (g**2).sum()) + 1e-30)
    sign = "+" if corr > 0 else "-"
    # first-arrival sample on center column xg=200 (1000m)
    cx = 200
    def first_t(col, thresh=0.05):
        mag = np.abs(col)
        m = mag.max(); idx = np.argmax(mag > thresh*m) if m>0 else 0
        return idx * dt
    t1s = first_t(s[:, cx]); t1g = first_t(g[:, cx])
    print(f"{k+1:>3d} {ss:>10.2e} {gs:>10.2e} {gs/ss:>8.2f} {corr:>6.2f} {sign:>4} {t1s:>10.3f} {t1g:>10.3f}")
    stats.append((k, s, g, corr))

# panels: top=ship, mid=gen(scaled), bot=diff (ship − gen_scaled_sign)
fig, axes = plt.subplots(3, len(ks), figsize=(3.2*len(ks), 9), constrained_layout=True)
for j, (k, s, g, corr) in enumerate(stats):
    scale = s.std() / (g.std() + 1e-30)
    sign = np.sign(corr) if corr != 0 else 1
    g2 = g * scale * sign
    c = 3 * s.std()
    for row, d, ttl in zip(range(3), [s, g2, s - g2],
                           [f"ship k={k+1}", f"gen (scale={scale:.2f}, sign={sign:+.0f})",
                            f"ship − gen"]):
        axes[row, j].imshow(d, aspect="auto", cmap="gray", vmin=-c, vmax=c,
                            extent=[0, 2000, nt*dt, 0])
        axes[row, j].set_title(ttl, fontsize=9)
        if j == 0: axes[row, j].set_ylabel("t (s)")
        if row == 2: axes[row, j].set_xlabel("xg (m)")
fig.savefig(FIG / "panels.png", dpi=130); plt.close(fig)

# center-column trace overlay
fig, axes = plt.subplots(1, len(ks), figsize=(4.5*len(ks), 4), constrained_layout=True)
cx = 200
for ax, (k, s, g, corr) in zip(axes, stats):
    scale = s.std() / (g.std() + 1e-30); sign = np.sign(corr) if corr!=0 else 1
    ax.plot(t, s[:, cx], 'k-', lw=0.8, label='ship')
    ax.plot(t, g[:, cx] * scale * sign, 'r-', lw=0.8, alpha=0.7, label=f'gen·{scale:.1f}·{sign:+.0f}')
    ax.set_xlim(0, 1.2); ax.grid(True); ax.legend(fontsize=8)
    ax.set_title(f"k={k+1}  corr={corr:.2f}")
    ax.set_xlabel("t (s)")
fig.savefig(FIG / "traces.png", dpi=130); plt.close(fig)

# spectrum compare for pilot (k=20, cpg_21)
k = 20
s = pio.read_bin_2d(SHIP / f"cpg_{k+1}.bin", nt, ng)
g = pio.read_bin_2d(GEN  / f"cpg_{k+1}.bin", nt, ng)
freqs = np.fft.rfftfreq(nt, dt)
Ss = np.abs(np.fft.rfft(s[:, cx])); Gs = np.abs(np.fft.rfft(g[:, cx]))
fig, ax = plt.subplots(figsize=(7, 3.5), constrained_layout=True)
ax.semilogy(freqs, Ss / Ss.max(), 'k-', label='ship (pilot center xg=1000m)')
ax.semilogy(freqs, Gs / Gs.max(), 'r-', label='gen (scaled)')
ax.set_xlim(0, 150); ax.set_xlabel("Hz"); ax.set_ylabel("norm amp"); ax.grid(True); ax.legend()
fig.savefig(FIG / "spectrum_pilot.png", dpi=130); plt.close(fig)

print(f"\nfigs/diag_cpg/panels.png  traces.png  spectrum_pilot.png")
