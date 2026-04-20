import numpy as np

def load_vel(path, nz=201, nx=801):
    # Fortran column-major (nz,nx) written; reading as (nx,nz).T
    v = np.fromfile(path, dtype='<f4').reshape((nx, nz)).T.copy()
    return v

def load_p(path):
    return np.fromfile(path, dtype='<f4')

def load_coord(path, n_p=41, n_rec=401):
    """Returns list of dicts: {'p':..., 'xref':..., 'rec_x':ndarray, 'rec_z':ndarray}."""
    data = np.loadtxt(path)
    assert data.shape[0] == n_p * n_rec, f"coord rows {data.shape[0]} != {n_p*n_rec}"
    shots = []
    for ip in range(n_p):
        rows = data[ip*n_rec:(ip+1)*n_rec]
        shots.append({
            'zp1': float(rows[0, 2]),
            'p': float(rows[0, 3]),
            'xref': float(rows[0, 4]),
            'rec_x': rows[:, 5].astype(np.float32),
            'rec_z': rows[:, 6].astype(np.float32),
        })
    return shots
