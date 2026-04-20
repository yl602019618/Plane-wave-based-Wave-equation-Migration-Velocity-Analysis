import numpy as np

def ricker(nw: int, dt: float, freq: float) -> np.ndarray:
    """Translate of Fortran module_source.f90::ricker (Bowen Guo)."""
    timeshift = 1.41421356237309504880
    PI = 3.14159265358979
    tshift = timeshift / freq
    pi2 = np.sqrt(PI) / 2.0
    b = np.sqrt(6.0) / (PI * freq)
    const = 2.0 * np.sqrt(6.0) / b

    s = np.zeros(nw, dtype=np.float32)
    smax = 0.0
    for it in range(nw):
        tim1 = it * dt
        tim2 = tim1 - tshift
        u = const * tim2
        amp = ((u * u) / 4.0 - 0.5) * pi2 * np.exp(-u * u / 4.0)
        s[it] = -amp
        if smax < abs(amp):
            smax = abs(amp)
    smax *= 2.0
    s /= smax
    return s
