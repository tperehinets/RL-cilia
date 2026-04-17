"""Bijection between coefficient vector c = [c0, c1, c2] and a flat state index.

The state index is 0-based (unlike the 1-based MATLAB version):
    s = i0 + nVals*i1 + nVals^2*i2
where i_k = c_k - cmin.
"""

import numpy as np


def cilia_state_index(c, cmin: int, cmax: int) -> int:
    """Map c = [c0, c1, c2] in [cmin, cmax]^3 to a flat 0-based index."""
    c = np.asarray(c, dtype=int).ravel()
    nVals = cmax - cmin + 1

    i0 = c[0] - cmin
    i1 = c[1] - cmin
    i2 = c[2] - cmin

    if np.any(np.array([i0, i1, i2]) < 0) or np.any(np.array([i0, i1, i2]) > nVals - 1):
        raise ValueError("Coefficient out of bounds.")

    return int(i0 + nVals * i1 + nVals**2 * i2)


def cilia_index_state(s: int, cmin: int, cmax: int) -> np.ndarray:
    """Inverse of ``cilia_state_index``: flat index -> coefficient vector."""
    nVals = cmax - cmin + 1
    vals = np.arange(cmin, cmax + 1)

    i0 = s % nVals
    i1 = (s // nVals) % nVals
    i2 = s // (nVals**2)

    return np.array([vals[i0], vals[i1], vals[i2]], dtype=int)
