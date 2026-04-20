"""Experiment parameters for the mlayer / pwmva_warp reproduction.

Data is expected under ``<repo_root>/data/`` — override with env
``PWMVA_DATA_ROOT`` if you keep it elsewhere.
"""
import os
from dataclasses import dataclass
from pathlib import Path


DATA_ROOT = Path(os.environ.get(
    "PWMVA_DATA_ROOT",
    Path(__file__).resolve().parents[1] / "data"
))


@dataclass
class MlayerConfig:
    # grid
    nx: int = 801
    nz: int = 201
    dx: float = 2.5
    dz: float = 2.5
    # time
    nt: int = 3000
    dt: float = 6.0e-4
    # acquisition
    ns: int = 41
    ng: int = 401
    dg: float = 5.0
    is_pilot: int = 21
    # source
    freq: float = 40.0
    nw: int = 1500
    # PML (matches Fortran parfile NPML=100)
    npml: int = 100
    # velocity clamps
    vmin: float = 1500.0
    vmax: float = 2000.0
    # inversion defaults
    nit: int = 20
    lagz: int = 17
    eps_mask: int = 30
    top_mute: int = 30

    # paths relative to DATA_ROOT
    vel_true_file: str = "model/vel_201x801x2.5m.bin"
    vel_init_file: str = "model/velh_201x801x2.5m.bin"
    p_file: str = "model/p.bin"
    coord_file: str = "model/coord_pw_45t45.dat"
    source_file: str = "source.bin"
    cpg_dir: str = "cpg"

    def path(self, name: str) -> Path:
        return DATA_ROOT / getattr(self, name)

    @property
    def pilot0(self) -> int:
        return self.is_pilot - 1
