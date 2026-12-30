"""Check figure of a reduction: nods, background subtraction, PSFs, residual noise and angles."""
from __future__ import annotations

import glob
import os
from typing import Dict, List, Sequence

import numpy as np
from astropy.io import fits

from .figures import robust_limits, style


def check_figure(out: str, st: Dict, rows: Sequence[Dict], found: Sequence[List], nod: Sequence[int],
                 diag: Sequence[Dict], work: str, pstate: Dict) -> str:
    """Draw ``<dataset>_check.png``.

    Parameters
    ----------
    out : str
        Output folder.
    st : dict
        Settings (``dataset``, ``sides``, ``n_stars``).
    rows : sequence of dict
        Coadd rows with ``t_mid_s``, ``angle``, ``angle_computed``.
    found : sequence of list
        Star images per coadd.
    nod : sequence of int
        Nod position per coadd.
    diag : sequence of dict
        Background stage rows (``resid_sigma``, ``status``).
    work : str
        Work folder (``check_sub_*.npy``).
    pstate : dict
        Per-aperture product summaries (``fwhm_px``).

    Returns
    -------
    path : str
        The PNG written. Top: s1's position in the frame, one Viridis color per nod position;
        the robust residual sigma outside the stars against time; the angle used and the computed
        angle against time. Bottom: the first saved background-subtracted coadd (Inferno,
        1st-99th percentile) and each aperture's median PSF before the clean (Inferno, log10 of
        the peak-normalized image down to 1e-4).
    """
    plt = style()
    t_min = np.array([r["t_mid_s"] for r in rows]) / 60.0
    nod = np.asarray(nod)
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 5.3), constrained_layout=True)
    ax = axs[0, 0]
    nn = max(nod.max() + 1, 1)
    cmap = plt.get_cmap("viridis")
    for k in range(-1, nn):
        sel = np.nonzero(nod == k)[0]
        xs = [found[i][0][0] for i in sel if found[i] and found[i][0][2] > 0]
        ys = [found[i][0][1] for i in sel if found[i] and found[i][0][2] > 0]
        if xs:
            ax.plot(xs, ys, "o" if k >= 0 else "x", ms=3, color=cmap(k / max(nn - 1, 1)) if k >= 0 else "0.4",
                    label=f"Nod {k}" if k >= 0 else "No position")
    ax.ticklabel_format(useOffset=False)
    ax.margins(0.15)
    ax.set_xlabel("Star s1 X (px)")
    ax.set_ylabel("Star s1 Y (px)")
    ax.set_title("Nod Positions")
    if nn <= 6:
        ax.legend(fontsize=7, markerscale=2)
    ax = axs[1, 0]
    subs = sorted(glob.glob(os.path.join(work, "check_sub_*.npy")))
    if subs:
        img = np.load(subs[0])
        vmin, vmax = robust_limits(img, 1, 99)
        im = ax.imshow(img, cmap="inferno", vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax, location="bottom", shrink=0.9, aspect=25, pad=0.02, label="Counts (ADU)")
        ax.set_title(f"Coadd {int(os.path.basename(subs[0])[10:15])}, Subtracted")
        ax.set_xlabel("X (px)")
        ax.set_ylabel("Y (px)")
    for k, side in enumerate(st["sides"][:2]):
        ax = axs[1, 1 + k]
        p = os.path.join(out, f"{st['dataset']}_{side}_cube1_align_cen_median_PSF.fits")
        if os.path.exists(p):
            psf = fits.getdata(p).astype(float)
            psf = psf / np.nanmax(psf)
            r = psf.shape[0] // 2
            h = min(r, 60)
            im = ax.imshow(np.log10(np.clip(psf[r - h:r + h, r - h:r + h], 1e-4, None)), cmap="inferno",
                           vmin=-4, vmax=0, extent=(-h, h, -h, h))
            fig.colorbar(im, ax=ax, location="bottom", shrink=0.9, aspect=25, pad=0.02, label="Log10 (Peak = 1)")
            key = side if side in pstate else f"{side}_A"       # with split_nods, cube 1 is nod A
            ax.set_title(f"{key.upper().replace('_', ' Nod ')}: FWHM {pstate.get(key, {}).get('fwhm_px', float('nan')):.1f} px")
            ax.set_xlabel("ΔX (px)")
            ax.set_ylabel("ΔY (px)")
        else:
            ax.set_axis_off()
    ax = axs[0, 1]
    rs = np.array([d.get("resid_sigma", np.nan) if d else np.nan for d in diag], dtype=float)
    ax.plot(t_min, rs, ".", ms=2, color=cmap(0.3))
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Residual Sigma (ADU)")
    ax.set_title("Background-Subtracted Noise")
    ax = axs[0, 2]
    a = np.array([r["angle"] for r in rows], dtype=float)
    c = np.array([np.nan if r.get("angle_computed") is None else r["angle_computed"] for r in rows], dtype=float)
    ax.plot(t_min, a, "o", ms=2, color=cmap(0.2), label="Used")
    if np.isfinite(c).any():
        ax.plot(t_min, c, "-", lw=0.8, color=cmap(0.8), label="Computed")
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Parallactic Angle (deg)")
    ax.set_title("Angles")
    ax.legend(fontsize=7)
    fig.suptitle(f"{st['dataset']}: Reduction Check", fontsize=9)
    path = os.path.join(out, f"{st['dataset']}_check.png")
    if os.path.exists(path):
        raise FileExistsError(path)
    fig.savefig(path)
    plt.close(fig)
    return path
