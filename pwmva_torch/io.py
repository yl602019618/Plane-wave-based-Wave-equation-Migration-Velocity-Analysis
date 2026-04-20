"""Binary / ASCII I/O matching the Fortran package conventions.

All Fortran `write_binfile(file, arr, d1, d2, ...)` calls write the array
in column-major order (first axis fastest). So a (nz, nx) Fortran array
is on disk as z varying fastest; reading in NumPy requires::

    np.fromfile(path, np.float32).reshape((nx, nz)).T    # -> (nz, nx)
"""
from __future__ import annotations
from pathlib import Path
import numpy as np


def read_bin_2d(path, n_fast: int, n_slow: int, dtype=np.float32) -> np.ndarray:
    """Read a Fortran column-major 2D binary. Returns array shape (n_fast, n_slow)."""
    a = np.fromfile(path, dtype=dtype)
    if a.size != n_fast * n_slow:
        raise ValueError(f"{path}: size {a.size} != {n_fast}*{n_slow}")
    return a.reshape((n_slow, n_fast)).T.copy()


def read_bin_3d(path, n1: int, n2: int, n3: int, dtype=np.float32) -> np.ndarray:
    """Read a Fortran column-major 3D binary. Returns (n1, n2, n3)."""
    a = np.fromfile(path, dtype=dtype)
    if a.size != n1 * n2 * n3:
        raise ValueError(f"{path}: size {a.size} != {n1}*{n2}*{n3}")
    return a.reshape((n3, n2, n1)).transpose(2, 1, 0).copy()


def write_bin(path, arr: np.ndarray) -> None:
    """Write array in Fortran column-major order (matches module_io write_binfile)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.asarray(arr, dtype=np.float32).T.ravel().astype(np.float32).tofile(str(path))


def read_p(path) -> np.ndarray:
    return np.fromfile(path, dtype=np.float32)


def read_source(path) -> np.ndarray:
    return np.fromfile(path, dtype=np.float32)


def read_coord_pw(path, ns: int, ng: int):
    """Parse coord_pw_*.dat (ASCII) produced by module_acquisition2d.f90.

    Columns (1-based): proid, gid, zp1, p, xref_1, xg, zg, t
    - zp1 : plane-wave injection depth (m)
    - p   : ray parameter (s/m)
    - xref_1 : reference x for delay (m), the phase-zero column
    - xg, zg : receiver coordinates (m)
    """
    data = np.loadtxt(str(path))
    assert data.shape[0] == ns * ng, data.shape
    data = data.reshape((ns, ng, -1))
    return {
        "proid": data[:, 0, 0].astype(int),
        "zp1": data[:, 0, 2].astype(np.float32),
        "p": data[:, 0, 3].astype(np.float32),
        "xref_1": data[:, 0, 4].astype(np.float32),
        "xg": data[:, :, 5].astype(np.float32),   # (ns, ng)
        "zg": data[:, :, 6].astype(np.float32),   # (ns, ng)
        "t": data[:, :, 7].astype(np.float32),
    }
