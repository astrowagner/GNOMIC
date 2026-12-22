"""Check PcaBox.model's Gram-matrix algebra against an explicit PCA and least-squares fit.

A synthetic sky of three spatial modes with random amplitudes plus noise (sigma 0.5 ADU) is cut
into a 50-coadd library; a 51st coadd with an offset of 7 ADU is modeled with 0, 2, 3 and 6
components. Prints, per component count, the largest difference between PcaBox's model and an
explicit SVD + least-squares fit on the fit pixels, the two fitted offsets, and the residual
over the whole box, masked center included.

Usage
-----
    python3 tests/check_pcabox_math.py
"""
import os, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gnomic_reduce import pcabox


def main():
    """Run the check."""
    rng = np.random.default_rng(3)
    ny = nx = 120; h = 30; cx = cy = 60
    n = 50
    yy, xx = np.mgrid[0:ny, 0:nx]
    modes = [np.sin(xx / 7.0), np.cos(yy / 9.0), (xx - 60) * (yy - 60) / 3600.0]
    stack = np.empty((n + 1, ny, nx), np.float32)
    for j in range(n + 1):
        stack[j] = 100 + sum(rng.normal(0, 5) * m for m in modes) + rng.normal(0, 0.5, (ny, nx))
    stack[n] += 7.0                                    # target offset b = 7
    d = tempfile.mkdtemp()
    sp = os.path.join(d, "stack.f32"); stack.tofile(sp)
    lib = {"k": 0, "p": 0, "center": [cx, cy], "half": h, "members": list(range(n)), "targets": [n]}
    region = np.ones((ny, nx), bool); bad = np.zeros((ny, nx), bool); bad[10, 10] = True
    st = {"bg_fit_rin": 8.0, "pos_tol": 2.0, "bg_exclude_y": None}
    pcabox.build(sp, stack.shape, [lib], region, bad, st, os.path.join(d, "lib"), workers=1, log=lambda *a: None)
    t_s = np.arange(n + 1) * 10.0
    P = pcabox.PcaBox(os.path.join(d, "lib"), t_s)
    for kk in (0, 2, 3, 6):
        model, info = P.model(n, 0, stack[n], 0, kk)
        mask = np.load(os.path.join(d, "lib", "lib0_mask.npy"))
        Lm = np.stack([pcabox._box(stack[j], cx, cy, h)[mask] for j in range(n)]).astype(float)
        t = pcabox._box(stack[n], cx, cy, h)[mask].astype(float)
        mu = Lm.mean(0); D = Lm - mu
        U = np.linalg.svd(D, full_matrices=False)[2][:info["k"]]
        X = np.column_stack([U.T, np.ones(t.size)])
        coef = np.linalg.lstsq(X, t - mu, rcond=None)[0]
        ref = mu + X @ coef
        full = pcabox._box(stack[n], cx, cy, h)
        print(f"k={kk} used {info['k']}: max |model - explicit| on fit pixels {np.abs(model[mask] - ref).max():.2e} ADU; "
              f"b {info['b']:.3f} vs explicit {coef[-1]:.3f}; residual rms over whole box {np.nanstd(full - model):.3f} (noise 0.5)")


if __name__ == "__main__":
    main()
