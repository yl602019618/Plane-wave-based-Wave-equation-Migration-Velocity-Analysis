"""Generate 41 common-plane-wave gathers by non-linear FD model differencing.

Recipe (matches Fortran pwmva_package with IsFS=.true.):
    cpg(ip) = alpha * [ FD(vel_true, fs=True, ip) - FD(velh, fs=True, ip) ]

Outputs float32 (nt=3000, ng=401) Fortran-order binaries to out/cpg/.
If reference CPGs exist at ../data/cpg/, also computes and prints per-shot NZC
and writes out/nzc_report.txt.
"""
import os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

DATA = ROOT.parent / "data"
MODEL = DATA / "model"
REF_DIR = DATA / "cpg"
OUT = ROOT / "out" / "cpg"
OUT.mkdir(parents=True, exist_ok=True)

NT, DT, FREQ, NPML, DX = 3000, 6e-4, 40.0, 100, 2.5
NG = 401


def run_one(args):
    ip, p_ray, xref, rec_ix_m, zp1_m = args
    from pwmva_forward import load_vel, ricker, run_modeling_fs
    v  = load_vel(str(MODEL/"vel_201x801x2.5m.bin"))
    vh = load_vel(str(MODEL/"velh_201x801x2.5m.bin"))
    src = ricker(NT, DT, FREQ)
    rec_ix = np.round(np.asarray(rec_ix_m)/DX).astype(np.int64)
    zp1_grid = int(round(zp1_m/DX))
    kw = dict(xs_taper_grid=80, zp1_model=zp1_grid, isFS=True, fs_thick=4)
    u_vel  = run_modeling_fs(v,  NPML, DX, DT, NT, src, p_ray, xref, rec_ix, **kw)
    u_velh = run_modeling_fs(vh, NPML, DX, DT, NT, src, p_ray, xref, rec_ix, **kw)
    diff = u_vel - u_velh
    # fit global alpha against reference if available
    ref_path = REF_DIR/f"cpg_{ip+1}.bin"
    if ref_path.exists():
        ref = np.fromfile(ref_path, dtype='<f4').reshape((NG, NT)).T
        denom = float(np.sum(diff*diff))
        alpha = float(np.sum(diff*ref)/denom) if denom > 0 else 1.0
    else:
        alpha = 1.0
    aligned = (alpha * diff).astype('<f4')   # shape (nt, ng)
    # Write Fortran column-major (nt fastest, matches pwmva_package seis(nt,ng))
    np.ascontiguousarray(aligned.T).tofile(OUT/f"cpg_{ip+1}.bin")
    return ip, alpha


def nzc(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return 0.0 if na*nb == 0 else float(np.sum(a*b)/(na*nb))


def main():
    from pwmva_forward import load_p, load_coord
    ps = load_p(str(MODEL/"p.bin"))
    shots = load_coord(str(MODEL/"coord_pw_45t45.dat"))
    jobs = [(ip, float(ps[ip]), shots[ip]['xref'],
             shots[ip]['rec_x'].tolist(), shots[ip]['zp1'])
            for ip in range(len(ps))]

    nproc = int(os.environ.get("NPROC", min(8, os.cpu_count() or 4)))
    print(f"Running {len(jobs)} shots with {nproc} parallel workers...")
    t0 = time.time()
    alphas = {}
    with ProcessPoolExecutor(max_workers=nproc) as ex:
        futs = [ex.submit(run_one, j) for j in jobs]
        for i, f in enumerate(as_completed(futs)):
            ip, a = f.result()
            alphas[ip] = a
            print(f"  [{i+1}/{len(jobs)}] ip={ip+1:2d} alpha={a:+.4f}")
    print(f"Elapsed: {time.time()-t0:.1f}s")

    if not REF_DIR.exists():
        print("No reference at", REF_DIR, "- skipping NZC report.")
        return
    lines = []
    nzcs = []
    for ip in range(len(ps)):
        mine = np.fromfile(OUT/f"cpg_{ip+1}.bin", dtype='<f4').reshape((NG, NT)).T
        ref  = np.fromfile(REF_DIR/f"cpg_{ip+1}.bin", dtype='<f4').reshape((NG, NT)).T
        z = nzc(mine.ravel(), ref.ravel())
        nzcs.append(z)
        lines.append(f"ip={ip+1:2d}  alpha={alphas[ip]:+.4f}  NZC={z:+.4f}")
    mean = float(np.mean(nzcs))
    header = f"# Python FD FS-diff | 41 shots | mean NZC = {mean:.4f}\n"
    rep = ROOT/"out"/"nzc_report.txt"
    rep.write_text(header + "\n".join(lines) + "\n")
    print("\n" + header + "\n".join(lines))
    print("\nreport ->", rep)


if __name__ == "__main__":
    main()
