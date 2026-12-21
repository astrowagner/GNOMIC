"""Detector layouts of GNOMIC frames.

Three layouts are used, all for the 2048 x 2048 GeoSnap-18 array:

- R, the frame as read: shape (1024, 4096), quadrants Q1, Q2, Q5, Q6 side by side.
- A, the cold-test array (``assembled`` in readfits and the cold-test masks): rows 0-1023 are
  Q1|Q2 as read, rows 1024-2047 are Q5|Q6 flipped up-down.
- D, the detector picture: D[Y, X] = A[2047 - X, 2047 - Y], X to the right and Y up, the layout
  of gamma's subframe files (``gnomic_subframe.py``). The reduction works in D.
"""
from __future__ import annotations

import numpy as np

N = 2048


def raw_to_array(raw: np.ndarray) -> np.ndarray:
    """Assemble a frame as read into the cold-test array A.

    Parameters
    ----------
    raw : ndarray, shape (..., 1024, 4096)
        Frames as read.

    Returns
    -------
    a : ndarray, shape (..., 2048, 2048)
        A, rows 0-1023 = Q1|Q2 as read, rows 1024-2047 = Q5|Q6 flipped up-down.
    """
    return np.concatenate([raw[..., :, :2048], raw[..., ::-1, 2048:]], axis=-2)


def array_to_detector(a: np.ndarray) -> np.ndarray:
    """Turn the cold-test array A into the detector picture D.

    Parameters
    ----------
    a : ndarray, shape (..., 2048, 2048)
        A.

    Returns
    -------
    d : ndarray, shape (..., 2048, 2048)
        D[Y, X] = A[2047 - X, 2047 - Y].
    """
    return np.swapaxes(a[..., ::-1, ::-1], -1, -2)


def detector_to_array(d: np.ndarray) -> np.ndarray:
    """Turn the detector picture D back into the cold-test array A.

    Parameters
    ----------
    d : ndarray, shape (..., 2048, 2048)
        D.

    Returns
    -------
    a : ndarray, shape (..., 2048, 2048)
        A[r, c] = D[2047 - c, 2047 - r].
    """
    return np.swapaxes(d, -1, -2)[..., ::-1, ::-1]


def raw_to_detector(raw: np.ndarray) -> np.ndarray:
    """Turn frames as read into the detector picture D.

    Parameters
    ----------
    raw : ndarray, shape (..., 1024, 4096)
        Frames as read.

    Returns
    -------
    d : ndarray, shape (..., 2048, 2048)
        D, a view where possible.
    """
    return array_to_detector(raw_to_array(raw))


def quadrant_map() -> np.ndarray:
    """Name the readout quadrant of every detector pixel.

    Returns
    -------
    q : ndarray of int, shape (2048, 2048)
        1, 2, 5 or 6 at each D[Y, X], from the frame-as-read columns 0-1023 (Q1), 1024-2047
        (Q2), 2048-3071 (Q5) and 3072-4095 (Q6).
    """
    raw = np.empty((1024, 4096), dtype=np.int8)
    for k, q in enumerate((1, 2, 5, 6)):
        raw[:, 1024 * k:1024 * (k + 1)] = q
    return np.ascontiguousarray(raw_to_detector(raw))
