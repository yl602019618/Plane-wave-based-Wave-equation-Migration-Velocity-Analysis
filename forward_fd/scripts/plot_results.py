"""Generate comparison figures between generated and reference CPGs.

Produces in out/figures/:
  01_velocity.png       true vs background velocity
  02_source.png         Ricker wavelet
  03_nzc_bars.png       per-shot NZC bar chart
  04_gather_compare.png 5 shots x {ref, mine, residual}
  05_pilot_trace.png    pilot (ip=21) center-trace overlay
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

DATA = ROOT.parent / "data"
MODEL = DATA / "model"
REF_DIR = DATA / "cpg"
OUT_CPG = ROOT / "out" / "cpg"
FIG = ROOT / "out" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

NT, DT, NPML, DX = 3000, 6e-4, 100, 2.5
NG = 401
NZ, NX = 201, 801
DREC = 5.0

def rd(p, shape): return np.fromfile(p, dtype='<f4').reshape(shape)
def nzc(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return 0.0 if na*nb == 0 else float(np.sum(a*b)/(na*nb))

# 01 velocity models
vel  = rd(MODEL/"vel_201x801x2.5m.bin",  (NX, NZ)).T
velh = rd(MODEL/"velh_201x801x2.5m.bin", (NX, NZ)).T
fig, axs = plt.subplots(1, 3, figsize=(15, 3.2))
for ax, A, title in zip(axs,
                        [vel, velh, vel-velh],
                        ["vel (true)", "velh (background)", "vel - velh"]):
    im = ax.imshow(A, aspect="auto", cmap="jet", extent=[0, NX*DX, NZ*DX, 0])
    ax.set_title(title); ax.set_xlabel("x (m)"); ax.set_ylabel("z (m)")
    plt.colorbar(im, ax=ax, label="v (m/s)")
plt.tight_layout(); plt.savefig(FIG/"01_velocity.png", dpi=120); plt.close()

# 02 source
from pwmva_forward import ricker
t = np.arange(NT)*DT
s = ricker(NT, DT, 40.0)
fig, ax = plt.subplots(figsize=(10, 3.2))
ax.plot(t[:500], s[:500], lw=1)
ax.set_xlabel("t (s)"); ax.set_ylabel("amp")
ax.set_title(f"40 Hz Ricker source (peak={s.max():.3f} at t={t[np.argmax(np.abs(s))]*1e3:.1f} ms)")
plt.tight_layout(); plt.savefig(FIG/"02_source.png", dpi=120); plt.close()

# Require reference + generated
if not REF_DIR.exists() or not OUT_CPG.exists():
    print("Reference or generated CPG missing; only velocity/source plotted.")
    sys.exit(0)

# Compute NZC
nzcs, l2s = [], []
def rd_cpg(p):
    return np.fromfile(p, dtype='<f4').reshape((NG, NT)).T   # Fortran col-major → (NT, NG)

for ip in range(1, 42):
    mine = rd_cpg(OUT_CPG/f"cpg_{ip}.bin")
    ref  = rd_cpg(REF_DIR/f"cpg_{ip}.bin")
    nzcs.append(nzc(mine.ravel(), ref.ravel()))
    l2s.append(np.linalg.norm(mine-ref)/max(np.linalg.norm(ref), 1e-30))
nzcs = np.array(nzcs); l2s = np.array(l2s); ips = np.arange(1, 42)

# 03 bars
fig, axs = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
axs[0].bar(ips, nzcs, color=["g" if v >= 0.85 else ("orange" if v >= 0.5 else "r") for v in nzcs])
axs[0].axhline(0.85, color="k", ls=":", label="target 0.85")
axs[0].set_ylabel("NZC"); axs[0].legend()
axs[0].set_title(f"Per-shot NZC vs reference (mean={nzcs.mean():.4f}, min={nzcs.min():.3f})")
axs[1].bar(ips, l2s, color="steelblue")
axs[1].set_xlabel("plane-wave index ip"); axs[1].set_ylabel("L2 rel err")
plt.tight_layout(); plt.savefig(FIG/"03_nzc_bars.png", dpi=120); plt.close()

# 04 gather side-by-side
pick = [1, 11, 21, 31, 41]
fig, axs = plt.subplots(3, len(pick), figsize=(3.4*len(pick), 9), sharey=True)
for j, ip in enumerate(pick):
    mine = rd_cpg(OUT_CPG/f"cpg_{ip}.bin")
    ref  = rd_cpg(REF_DIR/f"cpg_{ip}.bin")
    diff = mine - ref
    vm = max(np.abs(ref).max(), 1e-30) * 0.2
    ext = [0, NG*DREC, NT*DT, 0]
    axs[0, j].imshow(ref,  aspect="auto", cmap="gray", vmin=-vm, vmax=vm, extent=ext)
    axs[0, j].set_title(f"ref  ip={ip}")
    axs[1, j].imshow(mine, aspect="auto", cmap="gray", vmin=-vm, vmax=vm, extent=ext)
    axs[1, j].set_title(f"mine ip={ip}  (NZC={nzcs[ip-1]:.3f})")
    axs[2, j].imshow(diff, aspect="auto", cmap="gray", vmin=-vm, vmax=vm, extent=ext)
    axs[2, j].set_title(f"diff ip={ip}"); axs[2, j].set_xlabel("x (m)")
for r, lab in enumerate(["reference", "mine (FS-diff)", "residual"]):
    axs[r, 0].set_ylabel(f"{lab}\nt (s)")
plt.tight_layout(); plt.savefig(FIG/"04_gather_compare.png", dpi=120); plt.close()

# 05 pilot center trace overlay
mine = rd_cpg(OUT_CPG/"cpg_21.bin")
ref  = rd_cpg(REF_DIR/"cpg_21.bin")
tr = NG // 2
tt = np.arange(NT) * DT
fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(tt, mine[:, tr], label=f"mine (FS-diff, NZC={nzcs[20]:.4f})", lw=0.9)
ax.plot(tt, ref[:, tr],  label="reference", lw=0.9, ls="--", alpha=0.8)
ax.set_xlabel("t (s)"); ax.set_ylabel("amp")
ax.set_title(f"Pilot (ip=21) center trace  #{tr}")
ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(FIG/"05_pilot_trace.png", dpi=120); plt.close()

print(f"figures -> {FIG}")
print(f"mean NZC = {nzcs.mean():.4f}, min = {nzcs.min():.3f}, max = {nzcs.max():.3f}")
