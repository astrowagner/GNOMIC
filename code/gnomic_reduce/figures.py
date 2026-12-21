"""Plain-matplotlib figure style for the reduction's check figures.

Kevin's rules: Inferno or Viridis color maps, full boxes, capitalized titles and axis titles,
American English. Sizes: a page width of 7.2 in, with text at 9, 8 and 7 pt (titles and axis
labels, legends and annotations, tick labels), so that the smallest text is 7 pt in print.
"""
from __future__ import annotations

PAGE_WIDTH_IN = 7.2


def style():
    """Set matplotlib's defaults for a check figure.

    Returns
    -------
    plt : module
        ``matplotlib.pyplot``, with the Agg backend (no display needed), the size ladder 9/8/7
        pt, full boxes, outward ticks, Inferno as the default color map and 200 dpi saving with
        a tight bounding box.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.titlelocation": "left",
        "axes.spines.top": True, "axes.spines.right": True, "xtick.direction": "out",
        "ytick.direction": "out", "image.cmap": "inferno", "image.origin": "lower",
        "image.interpolation": "nearest", "legend.frameon": False, "savefig.dpi": 200,
        "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    return plt


def robust_limits(img, lo: float = 1.0, hi: float = 99.0):
    """Display limits from percentiles of the finite pixels.

    Parameters
    ----------
    img : ndarray
        Image.
    lo, hi : float, default 1 and 99
        Percentiles.

    Returns
    -------
    vmin, vmax : float
        The two percentiles, or (0, 1) when no pixel is finite.
    """
    import numpy as np
    v = np.asarray(img)[np.isfinite(img)]
    if v.size == 0:
        return 0.0, 1.0
    a, b = np.percentile(v, [lo, hi])
    return float(a), float(b if b > a else a + 1)
